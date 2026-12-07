use crate::ops::{linear_backward, linear_forward};
use crate::tensor::{Matrix, TensorError};

const LN_EPS: f64 = 1e-5;

pub struct LnCache {
    pub xhat: Matrix,
    pub rstd: Vec<f64>,
}

pub fn layernorm_forward(x: &Matrix, gamma: &[f64], beta: &[f64]) -> (Matrix, LnCache) {
    let d = x.cols;
    assert_eq!(gamma.len(), d);
    assert_eq!(beta.len(), d);
    let mut y = Matrix::zeros(x.rows, d);
    let mut xhat = Matrix::zeros(x.rows, d);
    let mut rstd = vec![0.0; x.rows];
    for i in 0..x.rows {
        let row = x.row(i);
        let mean = row.iter().sum::<f64>() / d as f64;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d as f64;
        let r = 1.0 / (var + LN_EPS).sqrt();
        rstd[i] = r;
        for j in 0..d {
            let h = (row[j] - mean) * r;
            xhat.data[i * d + j] = h;
            y.data[i * d + j] = gamma[j] * h + beta[j];
        }
    }
    (y, LnCache { xhat, rstd })
}

pub fn layernorm_backward(
    dy: &Matrix,
    gamma: &[f64],
    cache: &LnCache,
) -> (Matrix, Vec<f64>, Vec<f64>) {
    let d = dy.cols;
    let mut dx = Matrix::zeros(dy.rows, d);
    let mut dgamma = vec![0.0; d];
    let mut dbeta = vec![0.0; d];
    for i in 0..dy.rows {
        let mut mean_dxh = 0.0;
        let mut mean_dxh_xh = 0.0;
        for j in 0..d {
            let g = dy.data[i * d + j];
            let xh = cache.xhat.data[i * d + j];
            dgamma[j] += g * xh;
            dbeta[j] += g;
            let dxh = g * gamma[j];
            mean_dxh += dxh;
            mean_dxh_xh += dxh * xh;
        }
        mean_dxh /= d as f64;
        mean_dxh_xh /= d as f64;
        for j in 0..d {
            let dxh = dy.data[i * d + j] * gamma[j];
            let xh = cache.xhat.data[i * d + j];
            dx.data[i * d + j] = cache.rstd[i] * (dxh - mean_dxh - xh * mean_dxh_xh);
        }
    }
    (dx, dgamma, dbeta)
}

pub struct FfnCache {
    pub x: Matrix,
    pub pre: Matrix,
    pub h: Matrix,
}

pub fn ffn_forward(
    x: &Matrix,
    w1: &Matrix,
    b1: &[f64],
    w2: &Matrix,
    b2: &[f64],
) -> Result<(Matrix, FfnCache), TensorError> {
    let pre = linear_forward(x, w1, b1)?;
    let mut h = pre.clone();
    for v in h.data.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    let y = linear_forward(&h, w2, b2)?;
    Ok((y, FfnCache { x: x.clone(), pre, h }))
}

pub struct FfnGrads {
    pub dx: Matrix,
    pub dw1: Matrix,
    pub db1: Vec<f64>,
    pub dw2: Matrix,
    pub db2: Vec<f64>,
}

pub fn ffn_backward(
    w1: &Matrix,
    w2: &Matrix,
    cache: &FfnCache,
    dy: &Matrix,
) -> Result<FfnGrads, TensorError> {
    let (mut dpre, dw2, db2) = linear_backward(&cache.h, w2, dy)?;
    for i in 0..dpre.data.len() {
        if cache.pre.data[i] <= 0.0 {
            dpre.data[i] = 0.0;
        }
    }
    let (dx, dw1, db1) = linear_backward(&cache.x, w1, &dpre)?;
    Ok(FfnGrads { dx, dw1, db1, dw2, db2 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(r: usize, c: usize, seed: f64) -> Matrix {
        let data = (0..r * c).map(|i| ((i as f64 + seed) * 0.37).sin()).collect();
        Matrix::new(r, c, data).unwrap()
    }

    fn dot(a: &Matrix, b: &Matrix) -> f64 {
        a.data.iter().zip(&b.data).map(|(x, y)| x * y).sum()
    }

    fn numgrad(p: &Matrix, f: &dyn Fn(&Matrix) -> f64) -> Vec<f64> {
        let eps = 1e-6;
        (0..p.data.len())
            .map(|i| {
                let (mut a, mut b) = (p.clone(), p.clone());
                a.data[i] += eps;
                b.data[i] -= eps;
                (f(&a) - f(&b)) / (2.0 * eps)
            })
            .collect()
    }

    fn assert_close(name: &str, analytic: &[f64], numeric: &[f64]) {
        assert_eq!(analytic.len(), numeric.len());
        for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
            assert!((a - n).abs() < 1e-6, "{name}[{i}]: analytic {a}, numeric {n}");
        }
    }

    #[test]
    fn layernorm_rows_are_normalized() {
        let x = pseudo(3, 4, 1.0);
        let (_, c) = layernorm_forward(&x, &[1.0; 4], &[0.0; 4]);
        for i in 0..3 {
            let mean: f64 = c.xhat.row(i).iter().sum::<f64>() / 4.0;
            assert!(mean.abs() < 1e-12);
        }
    }

    #[test]
    fn layernorm_gradients_match_finite_differences() {
        let x = pseudo(3, 4, 1.0);
        let gamma = Matrix::new(1, 4, vec![1.1, 0.9, -0.5, 1.3]).unwrap();
        let beta = Matrix::new(1, 4, vec![0.1, -0.2, 0.3, 0.0]).unwrap();
        let g = pseudo(3, 4, 7.0);

        let (_, cache) = layernorm_forward(&x, &gamma.data, &beta.data);
        let (dx, dgamma, dbeta) = layernorm_backward(&g, &gamma.data, &cache);

        let loss_x = |p: &Matrix| dot(&layernorm_forward(p, &gamma.data, &beta.data).0, &g);
        let loss_g = |p: &Matrix| dot(&layernorm_forward(&x, &p.data, &beta.data).0, &g);
        let loss_b = |p: &Matrix| dot(&layernorm_forward(&x, &gamma.data, &p.data).0, &g);

        assert_close("dx", &dx.data, &numgrad(&x, &loss_x));
        assert_close("dgamma", &dgamma, &numgrad(&gamma, &loss_g));
        assert_close("dbeta", &dbeta, &numgrad(&beta, &loss_b));
    }

    #[test]
    fn ffn_gradients_match_finite_differences() {
        let x = pseudo(3, 4, 1.0);
        let w1 = pseudo(4, 6, 2.0);
        let b1 = Matrix::new(1, 6, vec![0.1, -0.1, 0.2, 0.05, -0.3, 0.15]).unwrap();
        let w2 = pseudo(6, 4, 3.0);
        let b2 = Matrix::new(1, 4, vec![0.0, 0.1, -0.1, 0.2]).unwrap();
        let g = pseudo(3, 4, 9.0);

        let (_, cache) = ffn_forward(&x, &w1, &b1.data, &w2, &b2.data).unwrap();
        let gr = ffn_backward(&w1, &w2, &cache, &g).unwrap();

        let run = |x: &Matrix, w1: &Matrix, b1: &[f64], w2: &Matrix, b2: &[f64]| {
            dot(&ffn_forward(x, w1, b1, w2, b2).unwrap().0, &g)
        };
        assert_close("dx", &gr.dx.data, &numgrad(&x, &|p| run(p, &w1, &b1.data, &w2, &b2.data)));
        assert_close("dw1", &gr.dw1.data, &numgrad(&w1, &|p| run(&x, p, &b1.data, &w2, &b2.data)));
        assert_close("db1", &gr.db1, &numgrad(&b1, &|p| run(&x, &w1, &p.data, &w2, &b2.data)));
        assert_close("dw2", &gr.dw2.data, &numgrad(&w2, &|p| run(&x, &w1, &b1.data, p, &b2.data)));
        assert_close("db2", &gr.db2, &numgrad(&b2, &|p| run(&x, &w1, &b1.data, &w2, &p.data)));
    }
}
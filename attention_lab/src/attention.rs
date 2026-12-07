use crate::tensor::{Matrix, TensorError};

pub fn softmax_rows(s: &Matrix) -> Matrix {
    let mut p = Matrix::zeros(s.rows, s.cols);
    for i in 0..s.rows {
        let row = s.row(i);
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for j in 0..s.cols {
            let e = (row[j] - max).exp();
            p.data[i * s.cols + j] = e;
            sum += e;
        }
        for j in 0..s.cols {
            p.data[i * s.cols + j] /= sum;
        }
    }
    p
}

pub struct AttentionCache {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub p: Matrix,
}

pub fn attention_forward(
    x: &Matrix,
    wq: &Matrix,
    wk: &Matrix,
    wv: &Matrix,
) -> Result<(Matrix, AttentionCache), TensorError> {
    let q = x.matmul(wq)?;
    let k = x.matmul(wk)?;
    let v = x.matmul(wv)?;
    let scale = 1.0 / (q.cols as f64).sqrt();

    let mut s = q.matmul(&k.transpose())?;
    for i in 0..s.rows {
        for j in 0..s.cols {
            let idx = i * s.cols + j;
            s.data[idx] = if j > i { f64::NEG_INFINITY } else { s.data[idx] * scale };
        }
    }

    let p = softmax_rows(&s);
    let o = p.matmul(&v)?;
    Ok((o, AttentionCache { q, k, v, p }))
}

pub struct AttentionGrads {
    pub dx: Matrix,
    pub dwq: Matrix,
    pub dwk: Matrix,
    pub dwv: Matrix,
}

pub fn attention_backward(
    x: &Matrix,
    wq: &Matrix,
    wk: &Matrix,
    wv: &Matrix,
    cache: &AttentionCache,
    d_o: &Matrix,
) -> Result<AttentionGrads, TensorError> {
    let scale = 1.0 / (cache.q.cols as f64).sqrt();
    let p = &cache.p;

    let dv = p.transpose().matmul(d_o)?;
    let dp = d_o.matmul(&cache.v.transpose())?;

    let mut ds = Matrix::zeros(p.rows, p.cols);
    for i in 0..p.rows {
        let dot: f64 = (0..p.cols).map(|j| p.get(i, j) * dp.get(i, j)).sum();
        for j in 0..p.cols {
            ds.data[i * p.cols + j] = p.get(i, j) * (dp.get(i, j) - dot);
        }
    }

    let mut dq = ds.matmul(&cache.k)?;
    let mut dk = ds.transpose().matmul(&cache.q)?;
    for v in dq.data.iter_mut() { *v *= scale; }
    for v in dk.data.iter_mut() { *v *= scale; }

    let xt = x.transpose();
    let dwq = xt.matmul(&dq)?;
    let dwk = xt.matmul(&dk)?;
    let dwv = xt.matmul(&dv)?;

    let mut dx = dq.matmul(&wq.transpose())?;
    let dx_k = dk.matmul(&wk.transpose())?;
    let dx_v = dv.matmul(&wv.transpose())?;
    for i in 0..dx.data.len() {
        dx.data[i] += dx_k.data[i] + dx_v.data[i];
    }

    Ok(AttentionGrads { dx, dwq, dwk, dwv })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(r: usize, c: usize, d: &[f64]) -> Matrix {
        Matrix::new(r, c, d.to_vec()).unwrap()
    }

    #[test]
    fn softmax_rows_sum_to_one_and_handle_large_values() {
        let s = m(2, 3, &[1000.0, 1001.0, 1002.0, 0.0, 0.0, 0.0]);
        let p = softmax_rows(&s);
        for i in 0..2 {
            let sum: f64 = p.row(i).iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
        assert!((p.get(1, 0) - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn causal_mask_zeroes_future_and_first_row_is_one_hot() {
        let x = m(3, 2, &[0.5, 1.0, -1.0, 0.3, 0.8, -0.2]);
        let w = m(2, 2, &[0.1, 0.4, -0.3, 0.2]);
        let (_, c) = attention_forward(&x, &w, &w, &w).unwrap();
        assert_eq!(c.p.get(0, 1), 0.0);
        assert_eq!(c.p.get(0, 2), 0.0);
        assert_eq!(c.p.get(1, 2), 0.0);
        assert!((c.p.get(0, 0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn future_tokens_do_not_change_earlier_outputs() {
        let w = m(2, 2, &[0.1, 0.4, -0.3, 0.2]);
        let x1 = m(3, 2, &[0.5, 1.0, -1.0, 0.3, 0.8, -0.2]);
        let mut x2 = x1.clone();
        x2.data[4] = 9.0;
        x2.data[5] = -7.0;
        let (o1, _) = attention_forward(&x1, &w, &w, &w).unwrap();
        let (o2, _) = attention_forward(&x2, &w, &w, &w).unwrap();
        assert_eq!(o1.row(0), o2.row(0));
        assert_eq!(o1.row(1), o2.row(1));
    }

    fn pseudo(r: usize, c: usize, seed: f64) -> Matrix {
        let data = (0..r * c).map(|i| ((i as f64 + seed) * 0.37).sin()).collect();
        Matrix::new(r, c, data).unwrap()
    }

    fn loss(x: &Matrix, wq: &Matrix, wk: &Matrix, wv: &Matrix, g: &Matrix) -> f64 {
        let (o, _) = attention_forward(x, wq, wk, wv).unwrap();
        o.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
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

    fn assert_close(name: &str, analytic: &Matrix, numeric: &[f64]) {
        for (i, (a, n)) in analytic.data.iter().zip(numeric).enumerate() {
            assert!((a - n).abs() < 1e-6, "{name}[{i}]: analytic {a}, numeric {n}");
        }
    }

    #[test]
    fn attention_backward_matches_finite_differences() {
        let (x, wq, wk, wv) = (pseudo(4, 3, 1.0), pseudo(3, 2, 2.0), pseudo(3, 2, 3.0), pseudo(3, 2, 4.0));
        let g = pseudo(4, 2, 5.0);
        let (_, cache) = attention_forward(&x, &wq, &wk, &wv).unwrap();
        let gr = attention_backward(&x, &wq, &wk, &wv, &cache, &g).unwrap();

        assert_close("dx", &gr.dx, &numgrad(&x, &|p| loss(p, &wq, &wk, &wv, &g)));
        assert_close("dwq", &gr.dwq, &numgrad(&wq, &|p| loss(&x, p, &wk, &wv, &g)));
        assert_close("dwk", &gr.dwk, &numgrad(&wk, &|p| loss(&x, &wq, p, &wv, &g)));
        assert_close("dwv", &gr.dwv, &numgrad(&wv, &|p| loss(&x, &wq, &wk, p, &g)));
    }
}
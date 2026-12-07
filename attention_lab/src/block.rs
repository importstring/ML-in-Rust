use crate::layers::*;
use crate::mha::*;
use crate::tensor::{Matrix, TensorError};

#[derive(Clone)]
pub struct BlockParams {
    pub heads: usize,
    pub ln1_g: Vec<f64>,
    pub ln1_b: Vec<f64>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub ln2_g: Vec<f64>,
    pub ln2_b: Vec<f64>,
    pub w1: Matrix,
    pub fb1: Vec<f64>,
    pub w2: Matrix,
    pub fb2: Vec<f64>,
}

pub struct BlockCache {
    ln1: LnCache,
    mha: MhaCache,
    ln2: LnCache,
    ffn: FfnCache,
}

pub fn block_forward(p: &BlockParams, x: &Matrix) -> Result<(Matrix, BlockCache), TensorError> {
    let (a, ln1) = layernorm_forward(x, &p.ln1_g, &p.ln1_b);
    let (m, mha) = mha_forward(&a, &p.wq, &p.wk, &p.wv, &p.wo, p.heads)?;
    let h1 = add_matrices(x, &m);
    let (b, ln2) = layernorm_forward(&h1, &p.ln2_g, &p.ln2_b);
    let (f, ffn) = ffn_forward(&b, &p.w1, &p.fb1, &p.w2, &p.fb2)?;
    let out = add_matrices(&h1, &f);
    Ok((out, BlockCache { ln1, mha, ln2, ffn }))
}

pub struct BlockGrads {
    pub dx: Matrix,
    pub dln1_g: Vec<f64>,
    pub dln1_b: Vec<f64>,
    pub dwq: Matrix,
    pub dwk: Matrix,
    pub dwv: Matrix,
    pub dwo: Matrix,
    pub dln2_g: Vec<f64>,
    pub dln2_b: Vec<f64>,
    pub dw1: Matrix,
    pub dfb1: Vec<f64>,
    pub dw2: Matrix,
    pub dfb2: Vec<f64>,
}

pub fn block_backward(
    p: &BlockParams,
    cache: &BlockCache,
    dout: &Matrix,
) -> Result<BlockGrads, TensorError> {
    let f = ffn_backward(&p.w1, &p.w2, &cache.ffn, dout)?;
    let (d_h1_ln, dln2_g, dln2_b) = layernorm_backward(&f.dx, &p.ln2_g, &cache.ln2);
    let dh1 = add_matrices(dout, &d_h1_ln);

    let m = mha_backward(&p.wq, &p.wk, &p.wv, &p.wo, p.heads, &cache.mha, &dh1)?;
    let (dx_ln, dln1_g, dln1_b) = layernorm_backward(&m.dx, &p.ln1_g, &cache.ln1);
    let dx = add_matrices(&dh1, &dx_ln);

    Ok(BlockGrads {
        dx, dln1_g, dln1_b,
        dwq: m.dwq, dwk: m.dwk, dwv: m.dwv, dwo: m.dwo,
        dln2_g, dln2_b,
        dw1: f.dw1, dfb1: f.db1, dw2: f.dw2, dfb2: f.db2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(r: usize, c: usize, seed: f64) -> Matrix {
        let data = (0..r * c).map(|i| ((i as f64 + seed) * 0.37).sin()).collect();
        Matrix::new(r, c, data).unwrap()
    }

    fn pvec(n: usize, base: f64) -> Vec<f64> {
        (0..n).map(|i| base + 0.1 * i as f64).collect()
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
            assert!((a - n).abs() < 1e-5, "{name}[{i}]: analytic {a}, numeric {n}");
        }
    }

    fn make_params() -> BlockParams {
        let (d, f) = (4, 6);
        BlockParams {
            heads: 2,
            ln1_g: pvec(d, 1.0),
            ln1_b: pvec(d, 0.0),
            wq: pseudo(d, d, 1.0),
            wk: pseudo(d, d, 2.0),
            wv: pseudo(d, d, 3.0),
            wo: pseudo(d, d, 4.0),
            ln2_g: pvec(d, 0.8),
            ln2_b: pvec(d, -0.1),
            w1: pseudo(d, f, 5.0),
            fb1: pvec(f, 0.05),
            w2: pseudo(f, d, 6.0),
            fb2: pvec(d, 0.0),
        }
    }

    fn loss(p: &BlockParams, x: &Matrix, g: &Matrix) -> f64 {
        dot(&block_forward(p, x).unwrap().0, g)
    }

    #[test]
    fn block_gradients_match_finite_differences() {
        let p = make_params();
        let x = pseudo(4, 4, 7.0);
        let g = pseudo(4, 4, 8.0);
        let (_, cache) = block_forward(&p, &x).unwrap();
        let gr = block_backward(&p, &cache, &g).unwrap();

        assert_close("dx", &gr.dx.data, &numgrad(&x, &|m| loss(&p, m, &g)));

        let mat = |name: &str, analytic: &Matrix, base: &Matrix, set: &dyn Fn(&mut BlockParams, &Matrix)| {
            let num = numgrad(base, &|m| {
                let mut q = p.clone();
                set(&mut q, m);
                loss(&q, &x, &g)
            });
            assert_close(name, &analytic.data, &num);
        };
        let vecc = |name: &str, analytic: &[f64], base: &[f64], set: &dyn Fn(&mut BlockParams, Vec<f64>)| {
            let wrapped = Matrix::new(1, base.len(), base.to_vec()).unwrap();
            let num = numgrad(&wrapped, &|m| {
                let mut q = p.clone();
                set(&mut q, m.data.clone());
                loss(&q, &x, &g)
            });
            assert_close(name, analytic, &num);
        };

        mat("dwq", &gr.dwq, &p.wq, &|q, m| q.wq = m.clone());
        mat("dwk", &gr.dwk, &p.wk, &|q, m| q.wk = m.clone());
        mat("dwv", &gr.dwv, &p.wv, &|q, m| q.wv = m.clone());
        mat("dwo", &gr.dwo, &p.wo, &|q, m| q.wo = m.clone());
        mat("dw1", &gr.dw1, &p.w1, &|q, m| q.w1 = m.clone());
        mat("dw2", &gr.dw2, &p.w2, &|q, m| q.w2 = m.clone());
        vecc("dln1_g", &gr.dln1_g, &p.ln1_g, &|q, v| q.ln1_g = v);
        vecc("dln1_b", &gr.dln1_b, &p.ln1_b, &|q, v| q.ln1_b = v);
        vecc("dln2_g", &gr.dln2_g, &p.ln2_g, &|q, v| q.ln2_g = v);
        vecc("dln2_b", &gr.dln2_b, &p.ln2_b, &|q, v| q.ln2_b = v);
        vecc("dfb1", &gr.dfb1, &p.fb1, &|q, v| q.fb1 = v);
        vecc("dfb2", &gr.dfb2, &p.fb2, &|q, v| q.fb2 = v);
    }

    #[test]
    fn block_is_causal() {
        let p = make_params();
        let x1 = pseudo(4, 4, 7.0);
        let mut x2 = x1.clone();
        for j in 0..4 {
            x2.data[3 * 4 + j] += 5.0;
        }
        let o1 = block_forward(&p, &x1).unwrap().0;
        let o2 = block_forward(&p, &x2).unwrap().0;
        for i in 0..3 {
            assert_eq!(o1.row(i), o2.row(i));
        }
    }
}
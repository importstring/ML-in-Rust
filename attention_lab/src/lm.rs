use crate::attention::softmax_rows;
use crate::block::*;
use crate::layers::*;
use crate::mha::add_matrices;
use crate::ops::*;
use crate::tensor::{Matrix, TensorError};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn uniform(&mut self, a: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * u - 1.0) * a
    }
}

fn rand_mat(rng: &mut Rng, r: usize, c: usize, a: f64) -> Matrix {
    let data = (0..r * c).map(|_| rng.uniform(a)).collect();
    Matrix { rows: r, cols: c, data }
}

#[derive(Clone)]
pub struct LmParams {
    pub tok_emb: Matrix,
    pub pos_emb: Matrix,
    pub blocks: Vec<BlockParams>,
    pub lnf_g: Vec<f64>,
    pub lnf_b: Vec<f64>,
    pub w_lm: Matrix,
    pub b_lm: Vec<f64>,
}

impl LmParams {
    pub fn init(vocab: usize, max_t: usize, d: usize, heads: usize, layers: usize, ffn: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s = 1.0 / (d as f64).sqrt();
        let blocks = (0..layers)
            .map(|_| BlockParams {
                heads,
                ln1_g: vec![1.0; d],
                ln1_b: vec![0.0; d],
                wq: rand_mat(&mut rng, d, d, s),
                wk: rand_mat(&mut rng, d, d, s),
                wv: rand_mat(&mut rng, d, d, s),
                wo: rand_mat(&mut rng, d, d, s),
                ln2_g: vec![1.0; d],
                ln2_b: vec![0.0; d],
                w1: rand_mat(&mut rng, d, ffn, s),
                fb1: vec![0.0; ffn],
                w2: rand_mat(&mut rng, ffn, d, 1.0 / (ffn as f64).sqrt()),
                fb2: vec![0.0; d],
            })
            .collect();
        LmParams {
            tok_emb: rand_mat(&mut rng, vocab, d, 0.1),
            pos_emb: rand_mat(&mut rng, max_t, d, 0.1),
            blocks,
            lnf_g: vec![1.0; d],
            lnf_b: vec![0.0; d],
            w_lm: rand_mat(&mut rng, d, vocab, s),
            b_lm: vec![0.0; vocab],
        }
    }

    pub fn slices(&self) -> Vec<&[f64]> {
        let mut v: Vec<&[f64]> = vec![&self.tok_emb.data, &self.pos_emb.data];
        for b in &self.blocks {
            v.push(&b.ln1_g); v.push(&b.ln1_b);
            v.push(&b.wq.data); v.push(&b.wk.data); v.push(&b.wv.data); v.push(&b.wo.data);
            v.push(&b.ln2_g); v.push(&b.ln2_b);
            v.push(&b.w1.data); v.push(&b.fb1); v.push(&b.w2.data); v.push(&b.fb2);
        }
        v.push(&self.lnf_g); v.push(&self.lnf_b);
        v.push(&self.w_lm.data); v.push(&self.b_lm);
        v
    }

    pub fn slices_mut(&mut self) -> Vec<&mut [f64]> {
        let mut v: Vec<&mut [f64]> = vec![&mut self.tok_emb.data, &mut self.pos_emb.data];
        for b in self.blocks.iter_mut() {
            v.push(&mut b.ln1_g); v.push(&mut b.ln1_b);
            v.push(&mut b.wq.data); v.push(&mut b.wk.data); v.push(&mut b.wv.data); v.push(&mut b.wo.data);
            v.push(&mut b.ln2_g); v.push(&mut b.ln2_b);
            v.push(&mut b.w1.data); v.push(&mut b.fb1); v.push(&mut b.w2.data); v.push(&mut b.fb2);
        }
        v.push(&mut self.lnf_g); v.push(&mut self.lnf_b);
        v.push(&mut self.w_lm.data); v.push(&mut self.b_lm);
        v
    }

    pub fn zeros_like(&self) -> LmParams {
        let mut z = self.clone();
        for s in z.slices_mut() {
            for x in s.iter_mut() {
                *x = 0.0;
            }
        }
        z
    }

    pub fn count(&self) -> usize {
        self.slices().iter().map(|s| s.len()).sum()
    }
}

pub struct LmCache {
    ids: Vec<usize>,
    blocks: Vec<BlockCache>,
    lnf: LnCache,
    h: Matrix,
}

pub fn lm_forward(p: &LmParams, ids: &[usize]) -> Result<(Matrix, LmCache), TensorError> {
    let t = ids.len();
    let d = p.tok_emb.cols;
    assert!(t <= p.pos_emb.rows, "sequence longer than max context");
    let tok = embedding_forward(ids, &p.tok_emb);
    let pos = Matrix::new(t, d, p.pos_emb.data[..t * d].to_vec())?;
    let mut x = add_matrices(&tok, &pos);

    let mut caches = Vec::with_capacity(p.blocks.len());
    for blk in &p.blocks {
        let (nx, c) = block_forward(blk, &x)?;
        x = nx;
        caches.push(c);
    }
    let (h, lnf) = layernorm_forward(&x, &p.lnf_g, &p.lnf_b);
    let logits = linear_forward(&h, &p.w_lm, &p.b_lm)?;
    Ok((logits, LmCache { ids: ids.to_vec(), blocks: caches, lnf, h }))
}

pub fn cross_entropy(logits: &Matrix, targets: &[usize]) -> (f64, Matrix) {
    assert_eq!(logits.rows, targets.len());
    let c = logits.cols;
    let n = targets.len() as f64;
    let mut d = softmax_rows(logits);
    let mut loss = 0.0;
    for i in 0..logits.rows {
        let row = logits.row(i);
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + row.iter().map(|z| (z - m).exp()).sum::<f64>().ln();
        loss += lse - row[targets[i]];
        d.data[i * c + targets[i]] -= 1.0;
    }
    for v in d.data.iter_mut() {
        *v /= n;
    }
    (loss / n, d)
}

pub fn lm_backward(p: &LmParams, cache: &LmCache, dlogits: &Matrix) -> Result<LmParams, TensorError> {
    let (dh, dw_lm, db_lm) = linear_backward(&cache.h, &p.w_lm, dlogits)?;
    let (mut dx, dlnf_g, dlnf_b) = layernorm_backward(&dh, &p.lnf_g, &cache.lnf);

    let mut bgrads = Vec::with_capacity(p.blocks.len());
    for (blk, c) in p.blocks.iter().zip(&cache.blocks).rev() {
        let g = block_backward(blk, c, &dx)?;
        dx = g.dx.clone();
        bgrads.push(g);
    }
    bgrads.reverse();

    let d = p.tok_emb.cols;
    let dtok = embedding_backward(&cache.ids, &dx, p.tok_emb.rows);
    let mut dpos = Matrix::zeros(p.pos_emb.rows, d);
    dpos.data[..dx.data.len()].copy_from_slice(&dx.data);

    let blocks = p
        .blocks
        .iter()
        .zip(bgrads)
        .map(|(b, g)| BlockParams {
            heads: b.heads,
            ln1_g: g.dln1_g, ln1_b: g.dln1_b,
            wq: g.dwq, wk: g.dwk, wv: g.dwv, wo: g.dwo,
            ln2_g: g.dln2_g, ln2_b: g.dln2_b,
            w1: g.dw1, fb1: g.dfb1, w2: g.dw2, fb2: g.dfb2,
        })
        .collect();

    Ok(LmParams {
        tok_emb: dtok, pos_emb: dpos, blocks,
        lnf_g: dlnf_g, lnf_b: dlnf_b, w_lm: dw_lm, b_lm: db_lm,
    })
}

pub fn lm_loss_and_grads(p: &LmParams, tokens: &[usize]) -> Result<(f64, LmParams), TensorError> {
    assert!(tokens.len() >= 2);
    let n = tokens.len();
    let (logits, cache) = lm_forward(p, &tokens[..n - 1])?;
    let (loss, dlogits) = cross_entropy(&logits, &tokens[1..]);
    let grads = lm_backward(p, &cache, &dlogits)?;
    Ok((loss, grads))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn lm_gradients_match_finite_differences() {
        let p = LmParams::init(6, 5, 4, 2, 2, 6, 42);
        let tokens = [1usize, 3, 2, 3, 0];
        let (loss, g) = lm_loss_and_grads(&p, &tokens).unwrap();
        assert!(loss.is_finite());

        let check = |name: &str, analytic: &Matrix, base: &Matrix, set: &dyn Fn(&mut LmParams, &Matrix)| {
            let num = numgrad(base, &|m| {
                let mut q = p.clone();
                set(&mut q, m);
                lm_loss_and_grads(&q, &tokens).unwrap().0
            });
            assert_close(name, &analytic.data, &num);
        };

        check("tok_emb", &g.tok_emb, &p.tok_emb, &|q, m| q.tok_emb = m.clone());
        check("pos_emb", &g.pos_emb, &p.pos_emb, &|q, m| q.pos_emb = m.clone());
        check("w_lm", &g.w_lm, &p.w_lm, &|q, m| q.w_lm = m.clone());
        check("blk0.wq", &g.blocks[0].wq, &p.blocks[0].wq, &|q, m| q.blocks[0].wq = m.clone());
        check("blk1.w1", &g.blocks[1].w1, &p.blocks[1].w1, &|q, m| q.blocks[1].w1 = m.clone());
        check("blk1.wo", &g.blocks[1].wo, &p.blocks[1].wo, &|q, m| q.blocks[1].wo = m.clone());
    }

    #[test]
    fn slices_cover_all_params() {
        let p = LmParams::init(6, 5, 4, 2, 2, 6, 1);
        assert_eq!(p.slices().len(), 2 + 2 * 12 + 4);
        assert!(p.count() > 0);
    }
}
use crate::attention::softmax_rows;
use crate::lm::{lm_forward, LmParams, Rng};
use crate::tensor::Matrix;

pub fn generate(p: &LmParams, prompt: &[usize], n: usize, temp: f64, rng: &mut Rng) -> Vec<usize> {
    let mut toks = prompt.to_vec();
    let max_t = p.pos_emb.rows;
    for _ in 0..n {
        let start = toks.len().saturating_sub(max_t);
        let (logits, _) = lm_forward(p, &toks[start..]).unwrap();
        let last = logits.row(logits.rows - 1);
        let next = if temp <= 0.0 {
            last.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0
        } else {
            let scaled = Matrix {
                rows: 1,
                cols: last.len(),
                data: last.iter().map(|z| z / temp).collect(),
            };
            let pr = softmax_rows(&scaled);
            let u = (rng.uniform(1.0) + 1.0) / 2.0;
            let mut acc = 0.0;
            let mut pick = last.len() - 1;
            for (i, &q) in pr.data.iter().enumerate() {
                acc += q;
                if u < acc {
                    pick = i;
                    break;
                }
            }
            pick
        };
        toks.push(next);
    }
    toks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_extends_prompt_with_valid_tokens() {
        let p = LmParams::init(6, 8, 8, 2, 1, 16, 3);
        let mut rng = Rng::new(1);
        let out = generate(&p, &[1, 2], 20, 1.0, &mut rng);
        assert_eq!(out.len(), 22);
        assert!(out.iter().all(|&t| t < 6));
        assert_eq!(generate(&p, &[1, 2], 5, 0.0, &mut rng), generate(&p, &[1, 2], 5, 0.0, &mut rng));
    }
}
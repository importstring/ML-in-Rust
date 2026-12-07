use crate::lm::LmParams;

pub fn accumulate(dst: &mut LmParams, src: &LmParams, scale: f64) {
    for (d, s) in dst.slices_mut().into_iter().zip(src.slices()) {
        for (a, b) in d.iter_mut().zip(s) {
            *a += scale * b;
        }
    }
}

pub fn clip_grad_norm(g: &mut LmParams, max_norm: f64) -> f64 {
    let norm = g.slices().iter().flat_map(|s| s.iter()).map(|x| x * x).sum::<f64>().sqrt();
    if norm > max_norm {
        let k = max_norm / norm;
        for s in g.slices_mut() {
            for x in s.iter_mut() {
                *x *= k;
            }
        }
    }
    norm
}

pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    t: u32,
    m: LmParams,
    v: LmParams,
}

impl Adam {
    pub fn new(p: &LmParams, lr: f64) -> Self {
        Adam { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, t: 0, m: p.zeros_like(), v: p.zeros_like() }
    }

    pub fn step(&mut self, p: &mut LmParams, g: &LmParams) {
        let (b1, b2, eps, lr) = (self.beta1, self.beta2, self.eps, self.lr);
        self.t += 1;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);

        let ps = p.slices_mut();
        let gs = g.slices();
        let ms = self.m.slices_mut();
        let vs = self.v.slices_mut();
        for (((p, g), m), v) in ps.into_iter().zip(gs).zip(ms).zip(vs) {
            for i in 0..p.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                let mhat = m[i] / bc1;
                let vhat = v[i] / bc2;
                p[i] -= lr * mhat / (vhat.sqrt() + eps);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::lm_loss_and_grads;

    #[test]
    fn adam_memorizes_tiny_sequence() {
        let mut p = LmParams::init(6, 8, 8, 2, 1, 16, 7);
        let tokens = [1usize, 3, 2, 3, 0, 4];
        let mut opt = Adam::new(&p, 0.01);
        let first = lm_loss_and_grads(&p, &tokens).unwrap().0;
        let mut last = first;
        for _ in 0..300 {
            let (l, mut g) = lm_loss_and_grads(&p, &tokens).unwrap();
            clip_grad_norm(&mut g, 1.0);
            opt.step(&mut p, &g);
            last = l;
        }
        assert!(last < first * 0.1, "loss went {first} -> {last}");
    }

    #[test]
    fn clipping_limits_norm() {
        let p = LmParams::init(6, 8, 8, 2, 1, 16, 7);
        let (_, mut g) = lm_loss_and_grads(&p, &[1, 2, 3, 4]).unwrap();
        clip_grad_norm(&mut g, 1e-3);
        let n = g.slices().iter().flat_map(|s| s.iter()).map(|x| x * x).sum::<f64>().sqrt();
        assert!((n - 1e-3).abs() < 1e-9);
    }
}
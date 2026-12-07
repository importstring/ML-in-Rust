use attention_lab::lm::*;
use attention_lab::optim::*;
use attention_lab::sample::generate;
use std::fmt::Write as _;

fn rand_index(rng: &mut Rng, n: usize) -> usize {
    (((rng.uniform(1.0) + 1.0) / 2.0 * n as f64) as usize).min(n - 1)
}

fn eval_loss(p: &LmParams, val: &[usize], ctx: usize) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    let mut s = 0;
    while s + ctx + 1 <= val.len() {
        let (logits, _) = lm_forward(p, &val[s..s + ctx]).unwrap();
        let (l, _) = cross_entropy(&logits, &val[s + 1..s + ctx + 1]);
        sum += l;
        n += 1;
        s += ctx;
    }
    sum / n as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: train_lm <text file> [steps]");
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);

    let bytes = std::fs::read(path).expect("could not read file");
    let data: Vec<usize> = bytes.iter().map(|&b| b as usize).collect();

    let (ctx, batch, lr, seed) = (64usize, 4usize, 3e-3, 1u64);
    let split = data.len() * 9 / 10;
    let (train, val) = (&data[..split], &data[split..]);
    assert!(val.len() > ctx + 1, "file too small");

    let mut p = LmParams::init(256, ctx, 64, 4, 2, 256, seed);
    let mut opt = Adam::new(&p, lr);
    let mut rng = Rng::new(123);

    std::fs::create_dir_all("results").unwrap();
    let info = format!(
        "file: {path}\nsteps: {steps}\nparams: {}\nvocab: 256\nctx: {ctx}\nd_model: 64\nheads: 4\nlayers: 2\nffn: 256\n\
         batch: {batch}\nlr: {lr}\ninit_seed: {seed}\nbatch_seed: 123\ntrain_bytes: {}\nval_bytes: {}\nval_windows: fixed, non-overlapping, stride {ctx}\n",
        p.count(), train.len(), val.len()
    );
    std::fs::write("results/train_lm_run.txt", &info).unwrap();
    print!("{info}\n");

    let mut csv = String::from("step,train_loss_avg,val_loss,grad_norm,elapsed_s\n");
    let (mut window_sum, mut window_n) = (0.0, 0usize);
    let (mut best_val, mut best_step) = (f64::INFINITY, 0usize);
    let start = std::time::Instant::now();

    for step in 1..=steps {
        let mut grads = p.zeros_like();
        let mut loss_sum = 0.0;
        for _ in 0..batch {
            let s = rand_index(&mut rng, train.len() - ctx - 1);
            let (l, g) = lm_loss_and_grads(&p, &train[s..s + ctx + 1]).unwrap();
            loss_sum += l;
            accumulate(&mut grads, &g, 1.0 / batch as f64);
        }
        window_sum += loss_sum / batch as f64;
        window_n += 1;
        let norm = clip_grad_norm(&mut grads, 1.0);
        opt.step(&mut p, &grads);

        if step % 50 == 0 || step == 1 {
            let vl = eval_loss(&p, val, ctx);
            let tr = window_sum / window_n as f64;
            if vl < best_val {
                best_val = vl;
                best_step = step;
            }
            let t = start.elapsed().as_secs_f64();
            println!("step {step:5}  train {tr:.4}  val {vl:.4}  grad_norm {norm:.3}  {t:.1}s");
            writeln!(csv, "{step},{tr:.6},{vl:.6},{norm:.6},{t:.3}").unwrap();
            window_sum = 0.0;
            window_n = 0;
        }
    }
    std::fs::write("results/train_lm_curve.csv", &csv).unwrap();
    println!("\nbest val {best_val:.4} at step {best_step}");

    let prompt: Vec<usize> = data[..8].to_vec();
    let out = generate(&p, &prompt, 200, 0.8, &mut rng);
    let text: Vec<u8> = out.iter().map(|&t| t as u8).collect();
    println!("\n--- sample ---\n{}", String::from_utf8_lossy(&text));
}
/*
NN Chapter 02. Build a Nonlinear Multilayer Perceptron
[src/bin/nn_02_mlp.rs]

Goal: build reusable dense layers, compose them with ReLU, solve XOR by construction.
Convention (row vectors): x: D; W: D x O; b: O; forward(x): O.
XOR model: 2 -> 2 ReLU layer, then 2 -> 1 linear output.

Run:  cargo run --bin nn_02_mlp
Test: cargo test --bin nn_02_mlp
*/

use std::io::IsTerminal;

type Case = (&'static str, fn());

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "non-finite value: actual={actual}, expected={expected}"
    );
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.10}, expected={expected:.10}, tolerance={tolerance}"
    );
}

fn run_cases(cases: Vec<Case>) {
    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let mut passed = 0;
    println!("\nCORRECTNESS TESTS (not a fit score)");
    for (name, test) in &cases {
        let ok = std::panic::catch_unwind(*test).is_ok();
        if ok {
            passed += 1;
        }
        let status = if ok { "PASS" } else { "FAIL" };
        let ink = if !color { "" } else if ok { "\x1b[32m" } else { "\x1b[31m" };
        let reset = if color { "\x1b[0m" } else { "" };
        println!("  {ink}{status}{reset}  {name}");
    }
    println!("Summary: {passed}/{} cases passed", cases.len());
    assert_eq!(passed, cases.len(), "Correctness suite failed");
}

#[derive(Clone)]
struct Dense {
    w: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl Dense {
    fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert!(!self.w.is_empty() && !self.b.is_empty());
        assert_eq!(x.len(), self.w.len());
        assert!(self.w.iter().all(|row| row.len() == self.b.len()));
        let mut y: Vec<f64> = vec![0.0; self.b.len()]; // out
        for j in 0..self.b.len() { // O
            for i in 0..self.w.len() { // D
                y[j] += self.w[i][j] * x[i]; // add activiations
            }
            y[j] += self.b[j]; // add bias
        }
        y // return y
    }
}

fn relu(xs: Vec<f64>) -> Vec<f64> {
    // into iter --> [... for _ in ...]
    // map --> [func(var) for ...]
    // .collect() --> convert from generator to vec
    xs.into_iter().map(|z: f64| z.max(0.0)).collect()
}

fn xor(x: &[f64], nonlinear: bool) -> f64 {
    let first = Dense {
        w: vec![vec![1.0, -1.0], vec![-1.0, 1.0]],
        b: vec![0.0; 2],
    };
    let second = Dense {
        w: vec![vec![1.0], vec![1.0]],
        b: vec![0.0],
    };
    let h = first.forward(x);
    second.forward(&if nonlinear { relu(h) } else { h })[0]
}

fn cases() -> Vec<Case> {
    vec![
        ("All XOR inputs", || {
            for (x, y) in [
                ([0.0, 0.0], 0.0),
                ([0.0, 1.0], 1.0),
                ([1.0, 0.0], 1.0),
                ([1.0, 1.0], 0.0),
            ] {
                close(xor(&x, true), y, 1e-12)
            }
        }),
        ("Nonsquare 2-to-3 dense layer", || {
            let m = Dense {
                w: vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
                b: vec![0.1, 0.2, 0.3],
            };
            let y = m.forward(&[2.0, -1.0]);
            for (a, b) in y.iter().zip([-1.9, -0.8, 0.3]) {
                close(*a, b, 1e-12)
            }
        }),
        ("Zero input returns biases", || {
            assert_eq!(
                Dense { w: vec![vec![4.0, -2.0]], b: vec![0.5, 1.5] }.forward(&[0.0]),
                vec![0.5, 1.5]
            )
        }),
        ("ReLU boundary and sign", || {
            assert_eq!(relu(vec![-2.0, 0.0, 3.0]), vec![0.0, 0.0, 3.0])
        }),
        ("Removing ReLU destroys this XOR representation", || {
            close(xor(&[0.0, 1.0], false), 0.0, 1e-12)
        }),
        ("Affine composition agrees with collapsed map", || {
            let a = Dense { w: vec![vec![2.0, 3.0]], b: vec![1.0, -1.0] };
            let b = Dense { w: vec![vec![4.0], vec![5.0]], b: vec![2.0] };
            for x in [-2.0, 0.0, 1.5] {
                close(b.forward(&a.forward(&[x]))[0], 23.0 * x + 1.0, 1e-12)
            }
        }),
    ]
}

fn demo() {
    for x in [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] {
        println!("x={x:?}: with ReLU={}, without ReLU={}", xor(&x, true), xor(&x, false));
    }
}

fn main() {
    println!("NN Chapter 02: Build a Nonlinear Multilayer Perceptron");
    run_cases(cases());
    println!("\nDEMONSTRATION");
    demo();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correctness_suite() {
        run_cases(cases());
    }
}
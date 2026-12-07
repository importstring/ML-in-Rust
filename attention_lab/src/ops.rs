use crate::tensor::{Matrix, TensorError};

pub fn linear_forward(x: &Matrix, w: &Matrix, b: &[f64]) -> Result<Matrix, TensorError> {
    let mut y = x.matmul(w)?;
    assert_eq!(b.len(), y.cols);
    for i in 0..y.rows {
        for j in 0..y.cols {
            y.data[i * y.cols + j] += b[j];
        }
    }
    Ok(y)
}

pub fn linear_backward(
    x: &Matrix,
    w: &Matrix,
    dy: &Matrix,
) -> Result<(Matrix, Matrix, Vec<f64>), TensorError> {
    let dx = dy.matmul(&w.transpose())?;
    let dw = x.transpose().matmul(dy)?;
    let mut db = vec![0.0; dy.cols];
    for i in 0..dy.rows {
        for j in 0..dy.cols {
            db[j] += dy.data[i * dy.cols + j];
        }
    }
    Ok((dx, dw, db))
}

pub fn embedding_forward(ids: &[usize], table: &Matrix) -> Matrix {
    let d = table.cols;
    let mut out = Matrix::zeros(ids.len(), d);
    for (t, &id) in ids.iter().enumerate() {
        assert!(id < table.rows, "token id {id} out of range");
        out.data[t * d..(t + 1) * d].copy_from_slice(table.row(id));
    }
    out
}

pub fn embedding_backward(ids: &[usize], dout: &Matrix, vocab: usize) -> Matrix {
    let d = dout.cols;
    let mut dtable = Matrix::zeros(vocab, d);
    for (t, &id) in ids.iter().enumerate() {
        for j in 0..d {
            dtable.data[id * d + j] += dout.data[t * d + j];
        }
    }
    dtable
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(r: usize, c: usize, d: &[f64]) -> Matrix {
        Matrix::new(r, c, d.to_vec()).unwrap()
    }

    // L = sum(Y * G), so dL/dY = G
    fn loss(x: &Matrix, w: &Matrix, b: &[f64], g: &Matrix) -> f64 {
        let y = linear_forward(x, w, b).unwrap();
        y.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn linear_gradients_match_finite_differences() {
        let x = m(2, 3, &[0.5, -1.0, 2.0, 1.5, 0.3, -0.7]);
        let w = m(3, 2, &[0.1, -0.2, 0.4, 0.3, -0.5, 0.8]);
        let b = [0.05, -0.1];
        let g = m(2, 2, &[1.0, -2.0, 0.5, 3.0]);
        let (dx, dw, db) = linear_backward(&x, &w, &g).unwrap();
        let eps = 1e-6;

        for idx in 0..w.data.len() {
            let (mut wp, mut wm) = (w.clone(), w.clone());
            wp.data[idx] += eps;
            wm.data[idx] -= eps;
            let num = (loss(&x, &wp, &b, &g) - loss(&x, &wm, &b, &g)) / (2.0 * eps);
            assert!((num - dw.data[idx]).abs() < 1e-6, "dw[{idx}]");
        }
        for idx in 0..x.data.len() {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp.data[idx] += eps;
            xm.data[idx] -= eps;
            let num = (loss(&xp, &w, &b, &g) - loss(&xm, &w, &b, &g)) / (2.0 * eps);
            assert!((num - dx.data[idx]).abs() < 1e-6, "dx[{idx}]");
        }
        for j in 0..b.len() {
            let (mut bp, mut bm) = (b, b);
            bp[j] += eps;
            bm[j] -= eps;
            let num = (loss(&x, &w, &bp, &g) - loss(&x, &w, &bm, &g)) / (2.0 * eps);
            assert!((num - db[j]).abs() < 1e-6, "db[{j}]");
        }
    }

    #[test]
    fn embedding_repeated_ids_accumulate() {
        let ids = [2, 0, 2];
        let dout = m(3, 2, &[1.0, 1.0, 5.0, 5.0, 10.0, 20.0]);
        let dt = embedding_backward(&ids, &dout, 4);
        assert_eq!(dt.row(2), &[11.0, 21.0]);
        assert_eq!(dt.row(0), &[5.0, 5.0]);
        assert_eq!(dt.row(1), &[0.0, 0.0]);
    }

    #[test]
    fn embedding_forward_copies_rows() {
        let table = m(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(embedding_forward(&[2, 0], &table), m(2, 2, &[5.0, 6.0, 1.0, 2.0]));
    }
}
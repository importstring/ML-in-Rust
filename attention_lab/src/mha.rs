use crate::attention::softmax_rows;
use crate::tensor::{Matrix, TensorError};

pub fn add_matrices(a: &Matrix, b: &Matrix) -> Matrix {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    let data = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
    Matrix { rows: a.rows, cols: a.cols, data }
}

fn slice_cols(m: &Matrix, start: usize, width: usize) -> Matrix {
    let mut out = Matrix::zeros(m.rows, width);
    for i in 0..m.rows {
        let src = &m.data[i * m.cols + start..i * m.cols + start + width];
        out.data[i * width..(i + 1) * width].copy_from_slice(src);
    }
    out
}

fn write_cols(dst: &mut Matrix, start: usize, src: &Matrix) {
    for i in 0..src.rows {
        let at = i * dst.cols + start;
        dst.data[at..at + src.cols].copy_from_slice(src.row(i));
    }
}

fn core_forward(q: &Matrix, k: &Matrix, v: &Matrix) -> Result<(Matrix, Matrix), TensorError> {
    let scale = 1.0 / (q.cols as f64).sqrt();
    let mut s = q.matmul(&k.transpose())?;
    for i in 0..s.rows {
        for j in 0..s.cols {
            let idx = i * s.cols + j;
            s.data[idx] = if j > i { f64::NEG_INFINITY } else { s.data[idx] * scale };
        }
    }
    let p = softmax_rows(&s);
    let o = p.matmul(v)?;
    Ok((o, p))
}

fn core_backward(
    q: &Matrix,
    k: &Matrix,
    v: &Matrix,
    p: &Matrix,
    d_o: &Matrix,
) -> Result<(Matrix, Matrix, Matrix), TensorError> {
    let scale = 1.0 / (q.cols as f64).sqrt();
    let dv = p.transpose().matmul(d_o)?;
    let dp = d_o.matmul(&v.transpose())?;
    let mut ds = Matrix::zeros(p.rows, p.cols);
    for i in 0..p.rows {
        let dot: f64 = (0..p.cols).map(|j| p.get(i, j) * dp.get(i, j)).sum();
        for j in 0..p.cols {
            ds.data[i * p.cols + j] = p.get(i, j) * (dp.get(i, j) - dot);
        }
    }
    let mut dq = ds.matmul(k)?;
    let mut dk = ds.transpose().matmul(q)?;
    for x in dq.data.iter_mut() { *x *= scale; }
    for x in dk.data.iter_mut() { *x *= scale; }
    Ok((dq, dk, dv))
}

pub struct MhaCache {
    pub x: Matrix,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub ps: Vec<Matrix>,
    pub o: Matrix,
}

pub fn mha_forward(
    x: &Matrix,
    wq: &Matrix,
    wk: &Matrix,
    wv: &Matrix,
    wo: &Matrix,
    heads: usize,
) -> Result<(Matrix, MhaCache), TensorError> {
    let q = x.matmul(wq)?;
    let k = x.matmul(wk)?;
    let v = x.matmul(wv)?;
    assert_eq!(q.cols % heads, 0, "D must be divisible by heads");
    let dh = q.cols / heads;

    let mut o = Matrix::zeros(x.rows, q.cols);
    let mut ps = Vec::with_capacity(heads);
    for h in 0..heads {
        let (qh, kh, vh) = (slice_cols(&q, h * dh, dh), slice_cols(&k, h * dh, dh), slice_cols(&v, h * dh, dh));
        let (oh, p) = core_forward(&qh, &kh, &vh)?;
        write_cols(&mut o, h * dh, &oh);
        ps.push(p);
    }
    let y = o.matmul(wo)?;
    Ok((y, MhaCache { x: x.clone(), q, k, v, ps, o }))
}

pub struct MhaGrads {
    pub dx: Matrix,
    pub dwq: Matrix,
    pub dwk: Matrix,
    pub dwv: Matrix,
    pub dwo: Matrix,
}

pub fn mha_backward(
    wq: &Matrix,
    wk: &Matrix,
    wv: &Matrix,
    wo: &Matrix,
    heads: usize,
    cache: &MhaCache,
    dy: &Matrix,
) -> Result<MhaGrads, TensorError> {
    let dwo = cache.o.transpose().matmul(dy)?;
    let d_o = dy.matmul(&wo.transpose())?;
    let d = cache.q.cols;
    let dh = d / heads;

    let mut dq = Matrix::zeros(cache.x.rows, d);
    let mut dk = Matrix::zeros(cache.x.rows, d);
    let mut dv = Matrix::zeros(cache.x.rows, d);
    for h in 0..heads {
        let (qh, kh, vh) = (
            slice_cols(&cache.q, h * dh, dh),
            slice_cols(&cache.k, h * dh, dh),
            slice_cols(&cache.v, h * dh, dh),
        );
        let doh = slice_cols(&d_o, h * dh, dh);
        let (a, b, c) = core_backward(&qh, &kh, &vh, &cache.ps[h], &doh)?;
        write_cols(&mut dq, h * dh, &a);
        write_cols(&mut dk, h * dh, &b);
        write_cols(&mut dv, h * dh, &c);
    }

    let xt = cache.x.transpose();
    let dwq = xt.matmul(&dq)?;
    let dwk = xt.matmul(&dk)?;
    let dwv = xt.matmul(&dv)?;
    let dx = add_matrices(
        &add_matrices(&dq.matmul(&wq.transpose())?, &dk.matmul(&wk.transpose())?),
        &dv.matmul(&wv.transpose())?,
    );
    Ok(MhaGrads { dx, dwq, dwk, dwv, dwo })
}
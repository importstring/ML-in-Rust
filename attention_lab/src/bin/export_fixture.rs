use attention_lab::lm::*;
use attention_lab::tensor::Matrix;
use std::fmt::Write as _;

type Entry<'a> = (String, Vec<usize>, &'a [f64]);

fn mat<'a>(n: String, x: &'a Matrix) -> Entry<'a> {
    (n, vec![x.rows, x.cols], &x.data)
}

fn vecp<'a>(n: String, x: &'a [f64]) -> Entry<'a> {
    (n, vec![x.len()], x)
}

fn entries(p: &LmParams) -> Vec<Entry<'_>> {
    let mut v = vec![mat("tok_emb".into(), &p.tok_emb), mat("pos_emb".into(), &p.pos_emb)];
    for (i, b) in p.blocks.iter().enumerate() {
        let n = |s: &str| format!("blocks.{i}.{s}");
        v.push(vecp(n("ln1_g"), &b.ln1_g));
        v.push(vecp(n("ln1_b"), &b.ln1_b));
        v.push(mat(n("wq"), &b.wq));
        v.push(mat(n("wk"), &b.wk));
        v.push(mat(n("wv"), &b.wv));
        v.push(mat(n("wo"), &b.wo));
        v.push(vecp(n("ln2_g"), &b.ln2_g));
        v.push(vecp(n("ln2_b"), &b.ln2_b));
        v.push(mat(n("w1"), &b.w1));
        v.push(vecp(n("fb1"), &b.fb1));
        v.push(mat(n("w2"), &b.w2));
        v.push(vecp(n("fb2"), &b.fb2));
    }
    v.push(vecp("lnf_g".into(), &p.lnf_g));
    v.push(vecp("lnf_b".into(), &p.lnf_b));
    v.push(mat("w_lm".into(), &p.w_lm));
    v.push(vecp("b_lm".into(), &p.b_lm));
    v
}

fn json_arr(shape: &[usize], data: &[f64]) -> String {
    let mut s = String::from("{\"shape\":[");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 { s.push(','); }
        write!(s, "{d}").unwrap();
    }
    s.push_str("],\"data\":[");
    for (i, x) in data.iter().enumerate() {
        if i > 0 { s.push(','); }
        write!(s, "{x:?}").unwrap();
    }
    s.push_str("]}");
    s
}

fn json_map(es: &[Entry]) -> String {
    let parts: Vec<String> = es
        .iter()
        .map(|(n, sh, d)| format!("\"{n}\":{}", json_arr(sh, d)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn main() {
    let mut p = LmParams::init(11, 8, 8, 2, 2, 16, 5);
    let mut rng = Rng::new(99);
    for s in p.slices_mut() {
        for x in s.iter_mut() {
            *x += rng.uniform(0.05);
        }
    }

    let tokens = [3usize, 1, 4, 1, 5, 9, 2];
    let n = tokens.len();
    let (loss, grads) = lm_loss_and_grads(&p, &tokens).unwrap();
    let (logits, _) = lm_forward(&p, &tokens[..n - 1]).unwrap();

    let toks: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
    let json = format!(
        "{{\"config\":{{\"vocab\":{},\"max_t\":{},\"d\":{},\"heads\":{},\"layers\":{},\"ffn\":{}}},\
         \"tokens\":[{}],\"loss\":{:?},\"logits\":{},\"params\":{},\"grads\":{}}}",
        p.tok_emb.rows, p.pos_emb.rows, p.tok_emb.cols, p.blocks[0].heads,
        p.blocks.len(), p.blocks[0].fb1.len(),
        toks.join(","), loss,
        json_arr(&[logits.rows, logits.cols], &logits.data),
        json_map(&entries(&p)),
        json_map(&entries(&grads)),
    );

    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures");
    std::fs::create_dir_all(dir).unwrap();
    let path = format!("{dir}/parity_lm.json");
    std::fs::write(&path, json).unwrap();
    println!("wrote {path}  params={}  loss={loss:.12}", p.count());
}
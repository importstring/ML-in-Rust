import json, math, sys
import torch
import torch.nn.functional as F

from pathlib import Path
path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "fixtures" / "parity_lm.json"

torch.set_default_dtype(torch.float64)
fx = json.load(open(path))
cfg = fx["config"]
D, H, L = cfg["d"], cfg["heads"], cfg["layers"]

P = {
    n: torch.tensor(v["data"]).reshape(v["shape"]).requires_grad_()
    for n, v in fx["params"].items()
}


def block(i, x):
    g = lambda n: P[f"blocks.{i}.{n}"]
    T, dh = x.shape[0], D // H
    a = F.layer_norm(x, (D,), g("ln1_g"), g("ln1_b"), 1e-5)
    q, k, v = a @ g("wq"), a @ g("wk"), a @ g("wv")
    qh, kh, vh = (t.view(T, H, dh).transpose(0, 1) for t in (q, k, v))
    s = qh @ kh.transpose(1, 2) / math.sqrt(dh)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    p = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
    o = (p @ vh).transpose(0, 1).reshape(T, D)
    h1 = x + o @ g("wo")
    b = F.layer_norm(h1, (D,), g("ln2_g"), g("ln2_b"), 1e-5)
    f = torch.relu(b @ g("w1") + g("fb1")) @ g("w2") + g("fb2")
    return h1 + f


tokens = torch.tensor(fx["tokens"])
ids, targets = tokens[:-1], tokens[1:]
x = P["tok_emb"][ids] + P["pos_emb"][: len(ids)]
for i in range(L):
    x = block(i, x)
h = F.layer_norm(x, (D,), P["lnf_g"], P["lnf_b"], 1e-5)
logits = h @ P["w_lm"] + P["b_lm"]
loss = F.cross_entropy(logits, targets)
loss.backward()

TOL = 1e-10
ok = True


def report(name, ours, theirs):
    global ok
    diff = (ours - theirs).abs().max().item()
    flag = "ok" if diff < TOL else "FAIL"
    ok &= diff < TOL
    print(f"{flag:4} {name:18} max|diff| = {diff:.2e}")


rust_logits = torch.tensor(fx["logits"]["data"]).reshape(fx["logits"]["shape"])
report("logits", rust_logits, logits.detach())
report("loss", torch.tensor(fx["loss"]), loss.detach())
for n, v in fx["grads"].items():
    rg = torch.tensor(v["data"]).reshape(v["shape"])
    report("grad " + n, rg, P[n].grad)

print("\nPARITY PASSED" if ok else "\nPARITY FAILED")
sys.exit(0 if ok else 1)
# Machine Learning & Transformers from Scratch Offline
Around last year, I got bored of calling Python libraries and calling it ML. 
I wanted to go deeper, to learn about what all these algorithms actually did.
A visual wasn't enough. I wanted to build these things from scratch. At that same time, 
I realised my dev skills had atrophied with AI and even Google.
Even just using Python, I'd recycle code, copy answers
and call external libraries. In Rust, that wasn't an option. I wanted
to learn to code a compiled language and Rust seemed so cool to me.
I decided to learn it and in this repo, in the 200+ commits I've picked up
a shiny new tool—Rust!!!

To start, I had [Perplexity](https://perplexity.ai/ "Chatbot website")
generate some files with syntax guides at the top of the files like these:
```rust
// Python → Rust quick cheats
// def add(a, b): -> fn add(a: i32, b: i32) -> i32 { a + b }
// LUCKYNUM = 5 -> let LUCKYNUM: i32 = 5;
// array.append(3) -> arr.push(3);
```

Then I'd go back and fourth with the compiler, offline, 
sometimes on airplanes, and debug until either I gave up and used Google 
and eventually got help, and then would retry again offline. I've 
honestly just felt a lot happier and more fulfilled coding like this.
I was always the kid asking why "for the 2 millionth time!"

### Navigation:

- `src/solutions` where I put code solutions for the problems I worked through
  - `leatcode` — first lines of Rust solving Leetcode problems like 2sum
  - `nn` — working my way up to building a Neural Network from scratch.
  - `lm` — building up to the final project—attention from scratch.
- `attention_lab` where the final attention from scratch project is
- `attention_lab_notebook.ipynb` benchmarking `attention_lab` with Pytorch 

### 📌 Pinned Entries

<h4 style="margin-bottom:0;">Built a tiny language model</h4>
<p style="margin-top:0; font-size:0.85em;">
  <em>2026-12-06 · Pt. 2 Week 3</em>
</p>

I started today with some backprop through a 1D convolution + ReLU. Just built the backward and forward functions (`src/solutions/lm/nn_04_representations.rs`)

```rust
fn conv_backward(x: &[Row], k: &[Row; 2], b: f64, upstream: &[f64]) -> ([Row; 2], f64, Vec<Row>) {
    let (z, _) = conv(x, k, b);
    assert_eq!(z.len(), upstream.len());
    let (mut dk, mut db, mut dx) = ([[0.0; 2]; 2], 0.0, vec![[0.0; 2]; x.len()]);
    for t in 0..z.len() {
        let dz = if z[t] > 0.0 { upstream[t] } else { 0.0 };
        db += dz;
        for r in 0..2 {
            for j in 0..2 {
                dk[r][j] += dz * x[t + r][j];
                dx[t + r][j] += dz * k[r][j]
            }
        }
    }
    (dk, db, dx)
}
```

**Forward pass**

$$
S=\sum_t u[t]\,a[t],\qquad
a[t]=\max(0,z[t]),\qquad
z[t]=b+\sum_{r,j}K[r][j]\,X[t+r][j]
$$

**Gradient at the ReLU**

$$
\frac{\partial S}{\partial z[t]}
=\frac{\partial S}{\partial a[t]}\cdot\frac{\partial a[t]}{\partial z[t]}
=u[t]\cdot \mathrm{ReLU}'(z[t])
$$

$$
\frac{\partial a[t]}{\partial z[t]}=\mathrm{ReLU}'(z[t])=
\begin{cases}
1 & z[t]>0\\
0 & z[t]\le 0
\end{cases}
$$

**Local derivatives of z**

$$
\frac{\partial z[t]}{\partial b}=1,\qquad
\frac{\partial z[t]}{\partial K[r][j]}=X[t+r][j],\qquad
\frac{\partial z[t]}{\partial X[t+r][j]}=K[r][j]
$$

**Parameter and input gradients**

$$
\frac{\partial S}{\partial b}=\sum_t \frac{\partial S}{\partial z[t]}
$$

$$
\frac{\partial S}{\partial K[r][j]}=\sum_t \frac{\partial S}{\partial z[t]}\,X[t+r][j]
$$

$$
\frac{\partial S}{\partial X[s][j]}=\sum_{(t,r):\,t+r=s}\frac{\partial S}{\partial z[t]}\,K[r][j]
$$

Then I moved to language model problem and started working through it (`src/solutions/lm/nn_12_language_models.rs`). For me, it's not about getting the best time or algorithm but about understanding what's actually going on.

**Setup.** Vocabulary size $V=4$ (BOS=0, A=1, B=2, EOS=3). Parameters $W\in\mathbb{R}^{4\times 4}$. For previous token $i$, the logits are the row $z=W[i]$.

**Shifted pairs**

$$
\text{tokens}=(t_0,\dots,t_n)\;\Rightarrow\;\{(t_k,\,t_{k+1})\}_{k=0}^{n-1}
$$

**Probabilities (softmax with temperature $\tau>0$)**

$$
P(\text{next}=j\mid \text{prev}=i)=\mathrm{softmax}\!\left(\frac{W[i]}{\tau}\right)_j
=\frac{e^{W[i][j]/\tau}}{\sum_k e^{W[i][k]/\tau}}
$$

**Per-pair loss (negative log-likelihood)**

$$
L_i=-\ln P(y\mid i)=\log\sum_j e^{W[i][j]}-W[i][y]
$$

**Numerically stable form** (with $m=\max_j W[i][j]$)

$$
L_i=\ln\sum_j e^{\,W[i][j]-m}+\bigl(m-W[i][y]\bigr)
$$

**Batch loss over $N$ pairs**

$$
\mathcal{L}=\frac{1}{N}\sum_{(i,y)} L_i
$$

**Gradient with respect to the logits**

$$
\frac{\partial L_i}{\partial W[i][j]}=P(j\mid i)-\mathbf{1}[j=y]
$$

Only row $i$ (the previous token) receives gradient from this pair. All other rows get zero. Averaged over the batch:

$$
\frac{\partial \mathcal{L}}{\partial W[i][j]}
=\frac{1}{N}\sum_{(i',y):\,i'=i}\Bigl(P(j\mid i)-\mathbf{1}[j=y]\Bigr)
$$

**Full-batch gradient descent**

$$
W\leftarrow W-\eta\,\nabla_W\mathcal{L}
$$

**Perplexity**

$$
\mathrm{PPL}=\exp(\mathcal{L})
$$

For uniform logits over 4 tokens, $\mathcal{L}=\ln 4$ and $\mathrm{PPL}=4$.

**Greedy decoding**

$$
\text{next}=\arg\max_j W[\text{prev}][j],\qquad \text{stop when next}=\mathrm{EOS}
$$

Temperature scaling does not change the argmax. It only flattens the distribution when $\tau$ is large and sharpens it when $\tau$ is small:

$$
\tau>1:\ \text{flatter},\qquad \tau<1:\ \text{sharper}
$$

**Masked loss.** For a set of selected positions $S$:

$$
\mathcal{L}_{\text{masked}}=\frac{1}{|S|}\sum_{p\in S}\Bigl(\log\sum_j e^{z_p[j]}-z_p[y_p]\Bigr)
$$

Overall a bunch of fun but I think it's time to integrate this back in jupyter notebook and maybe build something to benchmark against a real ML library.


<h4 style="margin-bottom:0;">First Weeks into Learning Rust</h4>
<p style="margin-top:0; font-size:0.85em;">
  <em>2026-06-22 · Rust Learning week 3</em>
</p>

So I started on this journey realizing I had no idea what the functions I was calling were doing. I'd apply a softmax to some values that seemed very random to me following documentation, writing in my notes what intuitively everything did but I truely didn't understand what I was writing.

I've been working on MSE, matrix multiplication, dot products, relu, and then working that together to create a super simply feed forward network.

Basically I'm building myself up from the basics so that I have a strong understanding of how everything works.

It worked super nicely because I'd build in the bias function, the ReLu, and dot products and then on the very next mini challenge, use my old code for the new problem.

```Rust
pub fn matmul(...) { ...}
pub fn add_bias(...) {...}
pub fn relu(...) {...}

pub fn dense_forward(
    x: Vec<Vec<f32>>,
    w: Vec<Vec<f32>>,
    b: Vec<f32>,
) -> Option<Vec<Vec<f32>>> {
    if x.is_empty() || w.is_empty() || b.is_empty() {
        return None;
    }

    let z = Self::matmul(x, w);
    let z_b = Self::add_bias(z?, b);
    let y = Self::relu(z_b?);
    Some(y)
```

How I've been learning thusfar:
I've been leaning on AI to roadmap my progression from skillset to skillset and have it generate LeatCode style files for me to build ML stuff. It's been working great but I'm hoping I can reach out to someone more senior for some guidance on how they'd go from here.

```Rust
fn main() {
  println!("\x1b[1m\x1b[35mNN Runner: Dense Layer Forward\x1b[0m");

  // Identity-like layer, no bias
  print_result(
      "Test Case 1",
      vec![vec![1.0, 2.0]],
      vec![vec![1.0, 0.0], vec![0.0, 1.0]],
      vec![0.0, 0.0],
      Some(vec![vec![1.0, 2.0]]),
  );

  // ...
}
```

<h4 style="margin-bottom:0;">Moving into Softmax</h4>
<p style="margin-top:0; font-size:0.85em;">
  <em>2026-06-23 · Rust Learning week 4</em>
</p>

Softmax has kinda just been this mysterious function I'd call to turn this seemingly abitrary numbers into probablilities. Now I understand how it funcitons. It's really clean and also cool that it uses `e` a lot because that means the derative will be interesting to learn about later on down the road for maybe backprop.

So for softmax, the problem I did was a row by row softmax calculation. I wrote a general function, and then this sub function:

```Rust
pub fn softmax_row(xs: &Vec<f32>) -> Vec<f32> {
    let mut denominator = 0.0_f32;
    let mut out = Vec::new();

    for j in xs {
        denominator += j.exp();
    }

    for i in xs {
        out.push( i.exp() / denominator);
    }

    out
}
```

I decided to calculate the denominator first because I realized that exponential equations can take up a lot of memory and down the road that will be a concern once the numbers are larger. Basically I pulled up Victor Zhou's amazing article and implemented in Rust. Super cool dude! Basically copied this equation.

$$
\mathrm{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^n e^{x_j}}
$$

Other learnings:

```Rust
Vec::new(); // I'm prefering this over vec![]; currently
for row in &matrix { ... } // because row inherits the val from matrix
// it must be borrowed instead of just for row in matrix
let x = 43.32_f32; // Learned that I can just do _f32 and it's pretty

```

<h4 style="margin-bottom:0;">Built a multi-neuron, 2d net</h4>
<p style="margin-top:0; font-size:0.85em;">
  <em>2026-06-27 · Week 5</em>
</p>

Stil yet to add randomness to the wieghts and bias tuning process. Today I discovered this was really really hurting performance. Basically every neuron had the exact same wieght and bias. Basically a symetry, The ideal would be for each to symbolize a different trend and pattern in the data and then together they'll fidn the pattern.

I'm planning on doing a new activity where I do simply a bunch of exercises of just initializing a bunch of different random wieghts and biases. After all the whole goal of this project is building my ML understanding, not just speed with random functions in libraries.

I've been using this really cool browser extension lately for doing math. The `\partial` command has come in handy every day constantly. I've found once I understood the math and solved derivitives myself, things started making a lot more sense.

I kept looking at these solutions using "delta" all the while thinking how it's strange how I'm doing diff xi and diff for d_w and d_b instead of just setting diff as a universal term or something. It just so happened that I glanced at a solution with calculations for delta and realized it's just the first and second derivitive.

$$
\delta_j = \hat{y}_j - y_j
$$

I then calculated these manually for the second layer for learning purposes.

$$
\frac{\partial L}{\partial W^{(2)}_{h j}} = \delta_j \, a^{(1)}_h
\qquad
\frac{\partial L}{\partial b^{(2)}_j} = \delta_j
$$

$$
\delta^{(1)}_h
= \left( \sum_j W^{(2)}_{h j} \, \delta_j \right) \text{ReLU}'(z^{(1)}_h)
$$

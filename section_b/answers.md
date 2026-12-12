# Section B — LoRA and attention

## Q1. Trainable LoRA parameters

For a projection from $d_{in}$ to $d_{out}$, the frozen weight has shape
$d_{out}\times d_{in}$. LoRA learns $A$ of shape $r\times d_{in}$
and $B$ of shape $d_{out}\times r$. Their parameter count is
$r(d_{in}+d_{out})$. There are no biases.

The query width is $16\times128=2,048$. The eight key/value heads give
a width of $8\times128=1,024$ for **each** of K and V. The output projection
takes the concatenated query-head outputs, so its input width is 2,048.

| Projection | Input width | Output width | Calculation | Trainable parameters |
|---|---:|---:|---|---:|
| Query | 2,048 | 2,048 | 16 × (2,048 + 2,048) | 65,536 |
| Key | 2,048 | 1,024 | 16 × (2,048 + 1,024) | 49,152 |
| Value | 2,048 | 1,024 | 16 × (2,048 + 1,024) | 49,152 |
| Output | 2,048 | 2,048 | 16 × (2,048 + 2,048) | 65,536 |
| Gate | 2,048 | 6,144 | 16 × (2,048 + 6,144) | 131,072 |
| Up | 2,048 | 6,144 | 16 × (2,048 + 6,144) | 131,072 |
| Down | 6,144 | 2,048 | 16 × (6,144 + 2,048) | 131,072 |
| **One layer** | | | **229,376 + 393,216** | **622,592** |

Across the 28 layers, $28\times622,592=\mathbf{17,432,576}$ trainable parameters.

The calculation uses the dimensions in the written question. The Qwen3-0.6B training run used a different architecture and reported 10,092,544 trainable parameters.

## Q2. Scaling

With rank 16 and alpha 32, the update to the weight is $sBA$.

- Standard LoRA uses $s=\alpha/r=32/16=\mathbf{2}$.
- Rank-stabilized LoRA uses $s=\alpha/\sqrt r=32/4=\mathbf{8}$.

At this rank, the rsLoRA multiplier is four times the standard multiplier for the same matrices.

## Q3. Why scale attention scores?

Let $S=q\cdot k=\sum_{i=1}^{d_k}q_i k_i$. Assume independent, zero-mean, unit-variance coordinates across both vectors. Unit variance alone would not determine the result if the coordinates were correlated or had nonzero means.

Each product has mean zero and variance
$E[q_i^2]E[k_i^2]=1$. The independent terms add to give
$\mathrm{Var}(S)=d_k$. For this head, the unscaled standard deviation is
$\sqrt{128}=8\sqrt{2}\approx\mathbf{11.31}$.

Dividing by $\sqrt{d_k}$ brings the standard deviation to approximately 1.
Without scaling, increasing the head width can make one logit dominate softmax,
which leaves small gradients for most entries. Scaling keeps the logits in a
range where changes in the scores can still affect the attention weights.

## Q4. Zero initialization and merging

The adapted projection is $y=(W+sBA)x$. Initializing $B=0$ makes the first
forward pass identical to the pretrained projection. The random entries of
$A$ let $B$ receive a gradient on the first backward pass. Once $B$
changes, $A$ can also receive a gradient. If both matrices started at zero,
both adapter gradients would initially be zero.

In PEFT, assigning the result of `merged = model.merge_and_unload()` folds
the trained update into the base weights, $W_{\mathrm{merged}}=W+sBA$, and
returns a standalone model with the adapter modules removed. This avoids a
separate low-rank computation at inference. Switching or disabling that adapter
later requires reloading the original base and separate adapter. Saving the
merged model writes the full weights, while the submitted repository contains
the smaller adapter and tokenizer.

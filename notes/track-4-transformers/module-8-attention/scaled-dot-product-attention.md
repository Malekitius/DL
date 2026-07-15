# Scaled Dot-Product Attention

Scaled dot-product attention is the attention operation used inside Transformers. It compares queries and keys with dot products, scales the scores, applies softmax, and uses the resulting weights to mix values.

The core idea is:

```text
queries and keys -> similarity scores -> scaled scores -> softmax weights -> weighted values
```

## Formula

Given:

$$
Q \in \mathbb{R}^{T_q \times d_k}
$$

$$
K \in \mathbb{R}^{T_k \times d_k}
$$

$$
V \in \mathbb{R}^{T_k \times d_v}
$$

scaled dot-product attention is:

$$
\operatorname{Attention}(Q, K, V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

where:

- $Q$ contains query vectors.
- $K$ contains key vectors.
- $V$ contains value vectors.
- $d_k$ is the key/query dimension.
- $QK^\top$ produces attention scores.
- $\sqrt{d_k}$ prevents the dot products from becoming too large.

## Step-by-Step

First compute raw dot-product scores:

$$
S = QK^\top
$$

If $Q$ has $T_q$ query positions and $K$ has $T_k$ key positions, then:

$$
S \in \mathbb{R}^{T_q \times T_k}
$$

Each score is:

$$
s_{i,j} = q_i^\top k_j
$$

Then scale the scores:

$$
\tilde{S} = \frac{S}{\sqrt{d_k}}
$$

Then apply softmax row by row:

$$
A = \operatorname{softmax}(\tilde{S})
$$

Finally mix the values:

$$
Z = AV
$$

Each output vector $z_i$ is a weighted sum of value vectors:

$$
z_i = \sum_{j=1}^{T_k} \alpha_{i,j} v_j
$$

## Why Scale by $\sqrt{d_k}$?

The dot product adds up $d_k$ terms:

$$
q_i^\top k_j
=
\sum_{r=1}^{d_k} q_{i,r}k_{j,r}
$$

When $d_k$ is large, the dot products tend to have larger magnitude.

Large attention scores cause softmax to become very sharp. For example:

```text
softmax([1, 2, 3])       -> spread out probabilities
softmax([10, 20, 30])    -> almost all probability on the largest score
```

If softmax becomes too sharp early in training, gradients can become small for most positions. The model becomes overconfident before it has learned useful attention patterns.

Dividing by $\sqrt{d_k}$ keeps the score magnitudes more stable:

$$
\frac{q_i^\top k_j}{\sqrt{d_k}}
$$

This makes optimization easier.

## Intuition

The dot product measures compatibility:

```text
large positive score -> query and key match strongly
near zero score      -> weak or neutral match
large negative score -> poor match
```

Softmax turns these compatibility scores into attention weights.

The values are the information that gets passed forward. Queries and keys decide where to look; values are what gets collected.

## Masking

Before softmax, some scores can be masked by replacing them with a very negative number:

$$
-\infty
$$

After softmax, masked positions receive probability zero.

### Padding Mask

A padding mask blocks attention to `<pad>` tokens.

```text
I like cats <pad> <pad>
```

The model should not use the two padding positions as meaningful context.

### Causal Mask

A causal mask blocks attention to future positions.

For decoder self-attention:

```text
token i can attend only to tokens <= i
```

This prevents the model from seeing future target tokens during training.

## Minimal PyTorch Implementation

```python
import math
import torch
import torch.nn.functional as F


def scaled_dot_product_attention(queries, keys, values, mask=None):
    key_dim = keys.size(-1)

    scores = torch.matmul(queries, keys.transpose(-2, -1))
    scores = scores / math.sqrt(key_dim)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, values)

    return output, attention_weights
```

Expected shapes:

| Tensor | Shape |
| --- | --- |
| `queries` | `(..., query_length, key_dim)` |
| `keys` | `(..., key_length, key_dim)` |
| `values` | `(..., key_length, value_dim)` |
| `scores` | `(..., query_length, key_length)` |
| `attention_weights` | `(..., query_length, key_length)` |
| `output` | `(..., query_length, value_dim)` |

The leading `...` can represent a batch dimension, or both batch and attention-head dimensions.

## Why `torch.matmul` Instead of `torch.bmm`?

`torch.bmm` works for 3D tensors:

```text
(batch, n, m) x (batch, m, p)
```

`torch.matmul` is more general. It can handle attention tensors with more dimensions, for example:

```text
(batch, heads, query_length, key_dim)
x
(batch, heads, key_dim, key_length)
```

This is useful for multi-head attention.

## Complexity

The attention score matrix has shape:

$$
T_q \times T_k
$$

For self-attention, $T_q = T_k = T$, so the score matrix is:

$$
T \times T
$$

This gives quadratic complexity in sequence length:

$$
O(T^2)
$$

More precisely, computing $QK^\top$ costs:

$$
O(T^2 d_k)
$$

and multiplying attention weights by values costs:

$$
O(T^2 d_v)
$$

## Self-Attention and Cross-Attention

Scaled dot-product attention is a general operation.

In self-attention:

```text
Q, K, and V come from the same sequence
```

In cross-attention:

```text
Q comes from the decoder
K and V come from the encoder
```

The decoder query represents what the decoder needs at the current generation step. The encoder keys represent which source positions can match that need. The encoder values contain the source information that will be passed back to the decoder.

For example, in translation, if the decoder has already generated:

```text
I like
```

then its next query may be looking for the source token that should determine the next English word. If the source sentence is:

```text
я люблю кошек
```

the decoder query may match strongly with the encoder key for `кошек`. The attention weights then put most probability on that source position, and the decoder receives mostly the value vector from `кошек`.

So cross-attention can be read as:

```text
decoder query -> search encoder keys -> retrieve encoder values
```

The encoder acts like memory for the input sequence. The decoder reads from that memory while generating the output.

The same formula is used in both cases:

$$
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

## Key Takeaways

- Scaled dot-product attention computes similarities with $QK^\top$.
- The scores are divided by $\sqrt{d_k}$ to keep softmax from becoming too sharp.
- Softmax turns scores into attention weights.
- The attention weights mix value vectors.
- Masks are applied before softmax.
- This operation is the core attention primitive used by Transformers.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.

# Self-Attention

Self-attention is an attention mechanism where every token in a sequence attends to other tokens in the same sequence.

The core idea is:

```text
tokens in one sequence -> compare tokens with each other -> contextual token representations
```

Unlike RNNs, self-attention does not process tokens strictly from left to right. It builds relationships between token positions directly.

## Motivation

RNNs carry information through a hidden state:

$$
h_t = f(x_t, h_{t-1})
$$

This means information from token $x_1$ must pass through many recurrent steps before it can affect token $x_T$.

Self-attention creates a shorter path. Any token can directly look at any other token:

```text
token 1 <-> token 2 <-> token 3 <-> ... <-> token T
```

This helps with long-range dependencies and makes sequence computation easier to parallelize.

## From Token Embeddings to Contextual Embeddings

Start with a sequence of token embeddings:

$$
X = (x_1, x_2, \ldots, x_T)
$$

where:

$$
x_t \in \mathbb{R}^{d_{\text{model}}}
$$

A plain embedding only represents the token itself. Self-attention turns each token embedding into a contextual representation that depends on the other tokens in the same sequence.

For example, the word "bank" should have different representations in:

```text
river bank
```

and:

```text
bank account
```

Self-attention lets nearby and distant words influence the representation of "bank".

## Queries, Keys, and Values

Self-attention creates three vectors from each input token:

$$
q_t = W_Q x_t
$$

$$
k_t = W_K x_t
$$

$$
v_t = W_V x_t
$$

where:

- $q_t$ is the query for token $t$.
- $k_t$ is the key for token $t$.
- $v_t$ is the value for token $t$.
- $W_Q$, $W_K$, and $W_V$ are learned matrices.

Intuition:

| Vector | Role |
| --- | --- |
| Query | what this token is looking for |
| Key | what this token offers for matching |
| Value | information this token contributes |

In matrix form:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

## Attention Scores

For token $i$, compare its query $q_i$ with every key $k_j$:

$$
e_{i,j} = q_i^\top k_j
$$

The score $e_{i,j}$ measures how much token $i$ should attend to token $j$.

For all tokens at once:

$$
E = QK^\top
$$

If the sequence has length $T$, then:

$$
E \in \mathbb{R}^{T \times T}
$$

Each row corresponds to one query token. Each column corresponds to one key token.

## Attention Weights

The raw scores are converted into probabilities with softmax:

$$
A = \operatorname{softmax}(E)
$$

More explicitly:

$$
\alpha_{i,j}
=
\frac{\exp(e_{i,j})}
{\sum_{m=1}^{T}\exp(e_{i,m})}
$$

For each token $i$, the attention weights over all source positions sum to one:

$$
\sum_{j=1}^{T} \alpha_{i,j} = 1
$$

## Weighted Sum of Values

The output representation for token $i$ is a weighted sum of value vectors:

$$
z_i = \sum_{j=1}^{T} \alpha_{i,j} v_j
$$

In matrix form:

$$
Z = AV
$$

So the full self-attention operation is:

$$
Z = \operatorname{softmax}(QK^\top)V
$$

This formula is the unscaled version. Transformers use scaled dot-product attention:

$$
Z = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

The scaling term is covered in the next note.

## Self-Attention vs Bahdanau Attention

Bahdanau attention is usually used between a decoder and an encoder:

```text
decoder state attends to encoder states
```

Self-attention happens inside one sequence:

```text
tokens attend to tokens in the same sequence
```

In encoder self-attention, each source token can attend to all source tokens.

In decoder self-attention, each target token can usually attend only to previous target tokens. This requires a causal mask.

## Masks

Masks control which positions attention is allowed to use.

### Padding Mask

A padding mask prevents attention from looking at `<pad>` tokens.

If a batch contains padded sequences:

```text
I like cats <pad> <pad>
```

the model should not assign meaningful attention to the padding positions.

### Causal Mask

A causal mask prevents a decoder from looking into the future.

For language modeling, token $i$ should only attend to positions:

$$
1, 2, \ldots, i
$$

It should not attend to tokens:

$$
i+1, i+2, \ldots, T
$$

Without a causal mask, training would leak future tokens into the current prediction.

## Minimal PyTorch Implementation

```python
import math
import torch
from torch import nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, model_dim, key_dim, value_dim):
        super().__init__()
        self.query_projection = nn.Linear(model_dim, key_dim)
        self.key_projection = nn.Linear(model_dim, key_dim)
        self.value_projection = nn.Linear(model_dim, value_dim)

    def forward(self, x, mask=None):
        queries = self.query_projection(x)
        keys = self.key_projection(x)
        values = self.value_projection(x)

        scores = torch.bmm(queries, keys.transpose(1, 2))
        scores = scores / math.sqrt(keys.size(-1))

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights, values)

        return output, attention_weights
```

Expected shapes:

| Tensor | Shape |
| --- | --- |
| `x` | `(batch_size, sequence_length, model_dim)` |
| `queries` | `(batch_size, sequence_length, key_dim)` |
| `keys` | `(batch_size, sequence_length, key_dim)` |
| `values` | `(batch_size, sequence_length, value_dim)` |
| `scores` | `(batch_size, sequence_length, sequence_length)` |
| `attention_weights` | `(batch_size, sequence_length, sequence_length)` |
| `output` | `(batch_size, sequence_length, value_dim)` |

For each batch item, `attention_weights[i]` is a square matrix. Row `r` tells which tokens token `r` attends to.

## Causal Mask Example

```python
def causal_mask(sequence_length, device):
    mask = torch.tril(
        torch.ones(sequence_length, sequence_length, device=device)
    )
    return mask.unsqueeze(0)
```

For sequence length $4$, the causal mask is:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

This means:

- Token 1 can attend only to token 1.
- Token 2 can attend to tokens 1 and 2.
- Token 3 can attend to tokens 1, 2, and 3.
- Token 4 can attend to tokens 1, 2, 3, and 4.

## Why Self-Attention Matters

Self-attention became central because it has three major advantages:

- It connects distant tokens directly.
- It can be computed in parallel across sequence positions.
- It produces context-dependent token representations.

This is why Transformers replaced recurrent models in most modern language modeling, translation, and sequence understanding systems.

## Limitations

- Standard self-attention has quadratic cost in sequence length:

$$
O(T^2)
$$

- It does not know token order by itself, so Transformers add positional information.
- Attention weights are useful for inspection, but they are not always a complete explanation of model behavior.
- Very long sequences require memory-efficient attention variants or architectural changes.

## Key Takeaways

- Self-attention lets tokens in the same sequence attend to each other.
- Queries, keys, and values are learned projections of token embeddings.
- Attention scores come from comparing queries with keys.
- Attention weights are used to mix value vectors.
- Encoder self-attention can look at all positions; decoder self-attention needs a causal mask.
- The Transformer is built primarily from self-attention, feedforward layers, residual connections, and normalization.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.
- Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", 2014.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.

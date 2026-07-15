# Multi-Head Attention

Multi-head attention runs several scaled dot-product attention operations in parallel, then combines their outputs.

The core idea is:

```text
one attention head -> one way to look at the sequence
many attention heads -> many learned ways to look at the sequence
```

Instead of computing one attention pattern, the model computes multiple attention patterns at the same time.

![Multi-head attention flow](assets/multi-head-attention.svg)

## Motivation

A single attention head produces one attention distribution for each token. That can be limiting because tokens may need to track different relationships at once.

For example, in a sentence, one token may need information about:

- grammatical subject
- nearby adjective
- previous verb
- long-range dependency
- punctuation or phrase boundary

Multi-head attention gives the model several independent attention subspaces. Each head can learn a different kind of relationship.

## From Single-Head to Multi-Head

Single-head scaled dot-product attention is:

$$
\operatorname{Attention}(Q, K, V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

Multi-head attention first projects the inputs into separate query, key, and value representations for each head:

$$
\operatorname{head}_i
=
\operatorname{Attention}
(QW_i^Q, KW_i^K, VW_i^V)
$$

Then all heads are concatenated:

$$
H = [\operatorname{head}_1; \operatorname{head}_2; \ldots; \operatorname{head}_h]
$$

Finally, the concatenated result is projected back to the model dimension:

$$
\operatorname{MultiHead}(Q, K, V)
=
HW^O
$$

where:

- $h$ is the number of heads.
- $W_i^Q$, $W_i^K$, and $W_i^V$ are learned projections for head $i$.
- $W^O$ is the final output projection.

## Head Dimension

In Transformers, the model dimension is split across heads.

The model dimension $d_{\text{model}}$ is the size of each token representation inside the Transformer. If a batch has shape:

```text
(batch_size, sequence_length, d_model)
```

then each token is represented by a vector of length $d_{\text{model}}$.

If:

$$
d_{\text{model}} = 512
$$

and:

$$
h = 8
$$

then each head usually uses:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h} = 64
$$

So the model does not usually make attention eight times wider. It splits the representation into eight smaller heads.

The total concatenated size remains:

$$
h \cdot d_{\text{head}} = d_{\text{model}}
$$

## Shape Intuition

Start with input:

```text
x shape = (batch_size, sequence_length, model_dim)
```

After linear projections:

```text
queries shape = (batch_size, sequence_length, model_dim)
keys shape    = (batch_size, sequence_length, model_dim)
values shape  = (batch_size, sequence_length, model_dim)
```

Then split into heads:

```text
(batch_size, sequence_length, model_dim)
-> (batch_size, sequence_length, num_heads, head_dim)
-> (batch_size, num_heads, sequence_length, head_dim)
```

Each head now computes attention independently.

After attention:

```text
(batch_size, num_heads, sequence_length, head_dim)
```

Then combine heads:

```text
(batch_size, num_heads, sequence_length, head_dim)
-> (batch_size, sequence_length, num_heads, head_dim)
-> (batch_size, sequence_length, model_dim)
```

Finally, an output projection mixes information across heads.

## Minimal PyTorch Implementation

```python
import math
import torch
from torch import nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim, num_heads):
        super().__init__()

        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads

        self.query_projection = nn.Linear(model_dim, model_dim)
        self.key_projection = nn.Linear(model_dim, model_dim)
        self.value_projection = nn.Linear(model_dim, model_dim)
        self.output_projection = nn.Linear(model_dim, model_dim)

    def split_heads(self, x):
        batch_size, sequence_length, _ = x.shape

        x = x.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        )

        return x.transpose(1, 2)

    def combine_heads(self, x):
        batch_size, _, sequence_length, _ = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.view(
            batch_size,
            sequence_length,
            self.model_dim,
        )

    def forward(self, queries, keys, values, mask=None):
        queries = self.query_projection(queries)
        keys = self.key_projection(keys)
        values = self.value_projection(values)

        queries = self.split_heads(queries)
        keys = self.split_heads(keys)
        values = self.split_heads(values)

        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, values)

        attention_output = self.combine_heads(attention_output)
        output = self.output_projection(attention_output)

        return output, attention_weights
```

Expected shapes:

| Tensor | Shape |
| --- | --- |
| `queries` | `(batch_size, query_length, model_dim)` |
| `keys` | `(batch_size, key_length, model_dim)` |
| `values` | `(batch_size, key_length, model_dim)` |
| after `split_heads(queries)` | `(batch_size, num_heads, query_length, head_dim)` |
| after `split_heads(keys)` | `(batch_size, num_heads, key_length, head_dim)` |
| `scores` | `(batch_size, num_heads, query_length, key_length)` |
| `attention_weights` | `(batch_size, num_heads, query_length, key_length)` |
| attention output per head | `(batch_size, num_heads, query_length, head_dim)` |
| combined output | `(batch_size, query_length, model_dim)` |

## Mask Shapes

The mask must broadcast to the score shape:

```text
(batch_size, num_heads, query_length, key_length)
```

A causal mask often has shape:

```text
(1, 1, sequence_length, sequence_length)
```

A padding mask often has shape:

```text
(batch_size, 1, 1, key_length)
```

The singleton dimensions let the same mask apply across heads and query positions.

## Self-Attention and Cross-Attention

Multi-head attention can be used for both self-attention and cross-attention.

In self-attention:

```text
queries, keys, and values all come from the same sequence
```

Example:

```python
output, weights = attention(x, x, x, mask)
```

In cross-attention:

```text
queries come from the decoder
keys and values come from the encoder
```

Example:

```python
output, weights = attention(decoder_states, encoder_states, encoder_states, mask)
```

The same module can handle both cases because scaled dot-product attention only requires compatible query, key, and value tensors.

## Why Multiple Heads Help

Different heads can learn different attention patterns.

For example:

- One head may focus on nearby tokens.
- One head may focus on syntactic dependencies.
- One head may focus on previous entities.
- One head may focus on punctuation or boundaries.

This is not manually assigned. The model learns useful head behavior from the training objective.

The final output projection mixes information from all heads, so later layers receive one combined representation.

## Complexity

Multi-head attention still has quadratic complexity in sequence length.

For self-attention with sequence length $T$:

$$
O(T^2 d_{\text{model}})
$$

Splitting into heads changes how the model dimension is divided:

$$
h \cdot d_{\text{head}} = d_{\text{model}}
$$

So multi-head attention does not remove the $T^2$ attention matrix. It gives the model multiple learned attention subspaces.

## Key Takeaways

- Multi-head attention runs several attention heads in parallel.
- Each head has its own learned query, key, and value projections.
- The model dimension is split across heads using $d_{\text{head}} = d_{\text{model}} / h$.
- Heads are concatenated and passed through an output projection.
- Multi-head attention works for both self-attention and cross-attention.
- It is the main attention block used inside Transformers.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.

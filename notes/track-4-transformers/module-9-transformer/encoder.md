# Transformer Encoder

The Transformer encoder converts an input token sequence into contextual representations. Each output vector contains information about the token itself and the other tokens it attended to.

The core idea is:

```text
tokens -> embeddings + positions -> repeated encoder layers -> contextual token representations
```

The encoder does not generate text by itself. It builds a rich representation of the input sequence. This representation can be used for classification, retrieval, sequence labeling, or passed to a decoder in an encoder-decoder Transformer.

## Encoder Role

Given an input sequence:

$$
x = (x_1, x_2, \ldots, x_T)
$$

the encoder returns one vector per input token:

$$
H = (h_1, h_2, \ldots, h_T)
$$

where:

$$
h_t \in \mathbb{R}^{d_{\text{model}}}
$$

Each $h_t$ is contextual. It is not just the embedding of token $x_t$; it is the embedding of $x_t$ after interacting with the rest of the sequence through self-attention.

## High-Level Structure

A Transformer encoder contains:

1. Token embeddings
2. Positional information
3. A stack of encoder layers

Each encoder layer contains:

1. Multi-head self-attention
2. Add and LayerNorm
3. Position-wise feed-forward network
4. Add and LayerNorm

In compact form:

```text
x
-> multi-head self-attention
-> residual connection + LayerNorm
-> feed-forward network
-> residual connection + LayerNorm
```

This block is repeated $N$ times.

![Transformer encoder architecture](assets/transformer-encoder.svg)

## Input Embeddings

Token ids are first converted into vectors:

$$
E = \operatorname{Embedding}(x)
$$

If the batch has shape:

```text
(batch_size, sequence_length)
```

then the embedding output has shape:

```text
(batch_size, sequence_length, d_model)
```

The model dimension $d_{\text{model}}$ is the size of each token representation inside the Transformer.

## Positional Information

Self-attention by itself does not know token order. If we permute the input tokens, self-attention sees the same set of token vectors in a different order but has no built-in recurrence or convolution to encode position.

So the encoder adds positional information:

$$
X = E + P
$$

where:

- $E$ is the token embedding.
- $P$ is the positional encoding or learned positional embedding.
- $X$ is the input to the first encoder layer.

This lets the model distinguish:

```text
dog bites man
```

from:

```text
man bites dog
```

## Multi-Head Self-Attention

Inside the encoder, attention is self-attention:

```text
Q, K, and V all come from the same sequence
```

For an input $X$:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

Then scaled dot-product attention is:

$$
\operatorname{Attention}(Q, K, V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
$$

Multi-head attention applies this in several heads, concatenates the head outputs, and projects back to $d_{\text{model}}$.

The encoder uses a padding mask so attention ignores `<pad>` tokens.

## Residual Connection and LayerNorm

After self-attention, the encoder adds the original input back:

$$
Y = \operatorname{LayerNorm}(X + \operatorname{SelfAttention}(X))
$$

This is a residual connection.

It helps because:

- gradients can flow more easily through deep stacks;
- the layer can learn a modification of the input instead of a full replacement;
- the representation keeps access to the previous layer's information.

LayerNorm stabilizes the scale of activations.

## Feed-Forward Network

After attention, each token goes through the same feed-forward network independently:

$$
\operatorname{FFN}(y)
=
W_2 \sigma(W_1 y + b_1) + b_2
$$

Usually:

$$
W_1: d_{\text{model}} \rightarrow d_{\text{ff}}
$$

$$
W_2: d_{\text{ff}} \rightarrow d_{\text{model}}
$$

where $d_{\text{ff}}$ is larger than $d_{\text{model}}$.

For example, in the original Transformer:

$$
d_{\text{model}} = 512
$$

$$
d_{\text{ff}} = 2048
$$

The feed-forward network is position-wise: it is applied separately to each token vector, using the same weights for every position.

Then another residual connection and LayerNorm are applied:

$$
Z = \operatorname{LayerNorm}(Y + \operatorname{FFN}(Y))
$$

## Padding Mask

When sequences in a batch have different lengths, shorter sequences are padded:

```text
I like cats <pad> <pad>
```

The encoder should not use `<pad>` tokens as meaningful context.

A padding mask marks real tokens with `1` and padding tokens with `0`:

```text
1 1 1 0 0
```

During attention, masked positions are set to $-\infty$ before softmax, so they receive probability zero.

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
        x = x.view(batch_size, sequence_length, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def combine_heads(self, x):
        batch_size, _, sequence_length, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, sequence_length, self.model_dim)

    def forward(self, queries, keys, values, mask=None):
        queries = self.split_heads(self.query_projection(queries))
        keys = self.split_heads(self.key_projection(keys))
        values = self.split_heads(self.value_projection(values))

        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, values)
        attention_output = self.combine_heads(attention_output)

        return self.output_projection(attention_output), attention_weights


class TransformerEncoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, feedforward_dim, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(model_dim, num_heads)
        self.attention_norm = nn.LayerNorm(model_dim)
        self.feedforward_norm = nn.LayerNorm(model_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, model_dim),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        attention_output, attention_weights = self.self_attention(
            x,
            x,
            x,
            src_mask,
        )

        x = self.attention_norm(x + self.dropout(attention_output))

        feedforward_output = self.feedforward(x)
        x = self.feedforward_norm(x + self.dropout(feedforward_output))

        return x, attention_weights
```

This is a post-norm encoder layer: LayerNorm is applied after each residual addition. Many modern Transformers use pre-norm variants, where LayerNorm is applied before the sublayer.

## Shape Summary

| Tensor | Shape |
| --- | --- |
| token ids | `(batch_size, sequence_length)` |
| embeddings | `(batch_size, sequence_length, d_model)` |
| attention weights | `(batch_size, num_heads, sequence_length, sequence_length)` |
| encoder layer output | `(batch_size, sequence_length, d_model)` |
| encoder stack output | `(batch_size, sequence_length, d_model)` |

The encoder preserves sequence length. It changes each token representation by adding context from other tokens.

## Encoder Output Usage

The final encoder output can be used in different ways:

| Task | Usage |
| --- | --- |
| Text classification | pool the sequence or use a special classification token |
| Sequence labeling | classify each encoder output position |
| Retrieval | turn the sequence into an embedding |
| Encoder-decoder translation | pass encoder outputs to decoder cross-attention |

In encoder-decoder Transformers, the decoder reads the encoder output through cross-attention:

```text
decoder queries -> encoder keys and values
```

## Key Takeaways

- The Transformer encoder maps token ids to contextual token representations.
- Encoder self-attention lets every real token attend to every other real token.
- Positional information is needed because self-attention has no built-in order.
- Each encoder layer has self-attention, residual connections, LayerNorm, and a feed-forward network.
- The encoder output has the same sequence length as the input.
- The encoder is useful alone for understanding tasks or with a decoder for generation tasks.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.
- Jacob Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 2018.

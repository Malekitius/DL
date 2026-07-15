# Positional Encoding

Positional encoding gives a Transformer information about token order.

The core idea is:

```text
token meaning + token position -> input representation for attention
```

Self-attention compares tokens with each other, but by itself it does not know whether a token came first, second, or tenth. Positional information fixes this.

## Why Position Is Needed

RNNs process tokens in order:

```text
x_1 -> x_2 -> x_3 -> ... -> x_T
```

So order is built into the computation.

Self-attention processes all tokens together. Without position information, these two sentences would be difficult to distinguish:

```text
dog bites man
```

and:

```text
man bites dog
```

They contain the same tokens, but the order changes the meaning.

A Transformer needs explicit positional information because attention itself is mostly permutation-invariant: if the input tokens are shuffled and no position signal is added, the model has no direct way to know the original order.

## Adding Position to Token Embeddings

Token ids are first converted into embeddings:

$$
E = \operatorname{Embedding}(x)
$$

Then positional vectors are added:

$$
X = E + P
$$

where:

- $E$ is the token embedding.
- $P$ is the positional encoding or positional embedding.
- $X$ is the input to the first Transformer layer.

Both $E$ and $P$ have the same hidden dimension:

```text
(batch_size, sequence_length, d_model)
```

or $P$ may be stored as:

```text
(1, sequence_length, d_model)
```

and broadcast across the batch.

Example:

```text
token embedding for "cat":    [0.20,  0.50, -0.10]
position vector for position 3: [0.01, -0.04,  0.20]
final input vector:            [0.21,  0.46,  0.10]
```

The model receives both what the token is and where it appears.

## Fixed Sinusoidal Positional Encoding

The original Transformer used fixed sinusoidal positional encodings.

For position $\text{pos}$ and dimension index $i$:

$$
PE_{(\text{pos}, 2i)}
=
\sin
\left(
\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}
\right)
$$

$$
PE_{(\text{pos}, 2i+1)}
=
\cos
\left(
\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}
\right)
$$

Even dimensions use sine. Odd dimensions use cosine.

The result is a deterministic table:

```text
position 0 -> vector
position 1 -> vector
position 2 -> vector
...
```

No parameters are learned for fixed sinusoidal encoding.

## Why Sine and Cosine?

Sinusoidal encodings give each position a unique pattern across dimensions.

They also make relative position easier to represent. Because sine and cosine have regular wave structure, the encoding for position $\text{pos} + k$ can be related to the encoding for position $\text{pos}$.

This was useful in the original Transformer because the model could potentially generalize to sequence lengths longer than those seen during training.

## Learned Positional Embeddings

Many modern Transformers use learned positional embeddings.

Instead of computing position vectors with sine and cosine, the model learns a lookup table:

$$
P = \operatorname{Embedding}(\text{positions})
$$

For example:

```text
position 0 -> learned vector
position 1 -> learned vector
position 2 -> learned vector
...
```

These vectors are trained like other model parameters.

Learned positional embeddings are simple and effective, but they usually require a fixed maximum context length.

## Sinusoidal vs Learned Positions

| Type | Description | Main tradeoff |
| --- | --- | --- |
| Sinusoidal | fixed sine/cosine patterns | no learned parameters, can extrapolate better in principle |
| Learned absolute | learned vector per position | simple and strong, but tied to max length |

Both are usually added to token embeddings before the first Transformer layer.

## Absolute vs Relative Position

The encodings above are absolute:

```text
token is at position 7
```

Some modern architectures use relative position information:

```text
this token is 3 positions before that token
```

Relative methods modify attention scores based on distances between tokens. This can be more natural for long-context models because many language patterns depend more on relative distance than absolute index.

Examples of later positional methods include:

- relative position bias;
- rotary positional embeddings;
- ALiBi.

These are different from the original sinusoidal encoding, but they solve the same problem: giving attention access to order.

## Minimal PyTorch Implementation

```python
import math
import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, model_dim, max_length):
        super().__init__()

        positions = torch.arange(max_length).unsqueeze(1)
        div_terms = torch.exp(
            torch.arange(0, model_dim, 2) * (-math.log(10000.0) / model_dim)
        )

        pe = torch.zeros(max_length, model_dim)
        pe[:, 0::2] = torch.sin(positions * div_terms)
        pe[:, 1::2] = torch.cos(positions * div_terms[: pe[:, 1::2].shape[1]])

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, token_embeddings):
        sequence_length = token_embeddings.size(1)
        return token_embeddings + self.pe[:, :sequence_length]
```

Expected shapes:

| Tensor | Shape |
| --- | --- |
| `token_embeddings` | `(batch_size, sequence_length, model_dim)` |
| `self.pe` | `(1, max_length, model_dim)` |
| output | `(batch_size, sequence_length, model_dim)` |

`register_buffer` stores the positional encoding as part of the module state, but it is not a trainable parameter.

## Learned Positional Embedding in PyTorch

```python
class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, model_dim, max_length):
        super().__init__()
        self.position_embedding = nn.Embedding(max_length, model_dim)

    def forward(self, token_embeddings):
        batch_size, sequence_length, _ = token_embeddings.shape
        positions = torch.arange(
            sequence_length,
            device=token_embeddings.device,
        )
        positions = positions.unsqueeze(0).expand(batch_size, sequence_length)
        return token_embeddings + self.position_embedding(positions)
```

This version learns one vector per position.

## Key Takeaways

- Self-attention needs positional information because it has no built-in notion of order.
- Positional vectors are usually added to token embeddings before the first Transformer layer.
- Sinusoidal positional encoding is fixed and deterministic.
- Learned positional embeddings are trainable lookup tables.
- Modern Transformers often use more advanced relative or rotary positional methods.
- The purpose is always the same: tell the model where tokens are located.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.
- Peter Shaw, Jakob Uszkoreit, and Ashish Vaswani, "Self-Attention with Relative Position Representations", 2018.

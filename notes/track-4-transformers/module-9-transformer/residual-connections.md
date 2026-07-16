# Residual Connections

A residual connection adds a layer's input back to the layer's output.

The core idea is:

```text
output = input + learned change
```

Instead of forcing a layer to completely replace its input representation, residual connections let the layer learn a modification of that representation.

## Basic Formula

Given an input vector or tensor $x$ and a sublayer $F$:

$$
y = x + F(x)
$$

Here:

- $x$ is the original input.
- $F(x)$ is the transformation produced by a neural network layer.
- $x + F(x)$ is the residual output.

The addition is element-wise. It is not concatenation.

Example:

```text
x      = [1.0, 2.0, 3.0]
F(x)   = [0.1, 0.5, -0.2]
x+F(x) = [1.1, 2.5, 2.8]
```

Concatenation would be different:

```text
[x; F(x)] = [1.0, 2.0, 3.0, 0.1, 0.5, -0.2]
```

Transformers use addition, so the shape stays the same.

## Shape Requirement

Residual addition requires matching shapes:

```text
x shape:    (batch_size, sequence_length, d_model)
F(x) shape: (batch_size, sequence_length, d_model)
```

Then:

```text
x + F(x) shape: (batch_size, sequence_length, d_model)
```

This is why Transformer sublayers usually project their outputs back to $d_{\text{model}}$.

For example, multi-head attention concatenates head outputs and then applies an output projection:

$$
\operatorname{MultiHead}(X) \in \mathbb{R}^{T \times d_{\text{model}}}
$$

so it can be added back to:

$$
X \in \mathbb{R}^{T \times d_{\text{model}}}
$$

## Residual Connections in Transformer Encoder

An encoder layer has two residual connections.

After self-attention:

$$
Y = \operatorname{LayerNorm}(X + \operatorname{SelfAttention}(X))
$$

After the feed-forward network:

$$
Z = \operatorname{LayerNorm}(Y + \operatorname{FFN}(Y))
$$

In words:

```text
keep old representation + add attention update
keep old representation + add feed-forward update
```

## Residual Connections in Transformer Decoder

A decoder layer has three residual connections.

After masked self-attention:

$$
Y_1 = \operatorname{LayerNorm}(Y + \operatorname{MaskedSelfAttention}(Y))
$$

After cross-attention:

$$
Y_2 = \operatorname{LayerNorm}(Y_1 + \operatorname{CrossAttention}(Y_1, H))
$$

After the feed-forward network:

$$
Y_3 = \operatorname{LayerNorm}(Y_2 + \operatorname{FFN}(Y_2))
$$

The residual path lets information flow through the decoder even if a sublayer initially learns a weak or noisy transformation.

## Why Residual Connections Help

Deep networks are hard to train because gradients must pass through many layers. Residual connections create a direct path through the network.

Without residual connections:

```text
x -> layer1 -> layer2 -> layer3 -> ...
```

With residual connections:

```text
x -> layer1 + x -> layer2 + previous -> layer3 + previous -> ...
```

This helps because:

- gradients can flow more directly through deep stacks;
- layers can learn small updates instead of full replacements;
- useful information from earlier layers is easier to preserve;
- optimization becomes more stable.

## Identity Mapping Intuition

If a layer is not useful, a residual block can learn to make $F(x)$ close to zero:

$$
y = x + 0 = x
$$

So the block can behave approximately like an identity function.

This makes it easier to stack many layers. A layer does not have to be useful immediately; it can start close to doing nothing and later learn meaningful updates.

## Post-Norm and Pre-Norm

Residual connections are usually paired with LayerNorm.

In post-norm Transformers:

$$
y = \operatorname{LayerNorm}(x + F(x))
$$

LayerNorm is applied after the residual addition.

In pre-norm Transformers:

$$
y = x + F(\operatorname{LayerNorm}(x))
$$

LayerNorm is applied before the sublayer.

Short version:

```text
post-norm: x -> F(x) -> add x -> LayerNorm
pre-norm:  x -> LayerNorm -> F(x) -> add x
```

The original Transformer used post-norm. Many modern Transformers use pre-norm because it is usually more stable for very deep models.

## Minimal PyTorch Examples

Post-norm:

```python
from torch import nn


class PostNormResidualBlock(nn.Module):
    def __init__(self, sublayer, model_dim, dropout=0.1):
        super().__init__()
        self.sublayer = sublayer
        self.norm = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = self.sublayer(x)
        return self.norm(x + self.dropout(update))
```

Pre-norm:

```python
class PreNormResidualBlock(nn.Module):
    def __init__(self, sublayer, model_dim, dropout=0.1):
        super().__init__()
        self.sublayer = sublayer
        self.norm = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = self.sublayer(self.norm(x))
        return x + self.dropout(update)
```

Both versions add the original input back. They differ only in where LayerNorm is placed.

## In Transformer Code

Encoder self-attention residual:

```python
attention_output, _ = self.self_attention(x, x, x, src_mask)
x = self.attention_norm(x + self.dropout(attention_output))
```

Encoder feed-forward residual:

```python
feedforward_output = self.feedforward(x)
x = self.feedforward_norm(x + self.dropout(feedforward_output))
```

The same pattern appears in the decoder, with one extra residual connection around cross-attention.

## Key Takeaways

- A residual connection adds the input back to a sublayer output.
- The operation is element-wise addition, not concatenation.
- Shapes must match, usually `(batch_size, sequence_length, d_model)`.
- Residual connections help gradients flow through deep networks.
- They let layers learn updates instead of full replacements.
- Transformers use residual connections around attention and feed-forward sublayers.
- Post-norm applies LayerNorm after addition; pre-norm applies LayerNorm before the sublayer.

## References

- Kaiming He et al., "Deep Residual Learning for Image Recognition", 2015.
- Ashish Vaswani et al., "Attention Is All You Need", 2017.

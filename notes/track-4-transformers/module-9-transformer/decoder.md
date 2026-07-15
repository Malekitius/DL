# Transformer Decoder

The Transformer decoder generates an output sequence one token at a time. It uses masked self-attention to read previous target tokens and cross-attention to read encoder outputs.

The core idea is:

```text
previous target tokens -> decoder layers -> next-token logits
```

In an encoder-decoder Transformer, the encoder understands the source sequence, and the decoder generates the target sequence while looking back at the encoder output.

## Decoder Role

Given target tokens generated so far:

$$
y_{<u} = (y_1, y_2, \ldots, y_{u-1})
$$

and encoder outputs:

$$
H = (h_1, h_2, \ldots, h_T)
$$

the decoder predicts the next token:

$$
P(y_u \mid y_{<u}, x)
$$

The decoder is autoregressive: each new prediction depends on previous target tokens.

## High-Level Structure

A Transformer decoder contains:

1. Target token embeddings
2. Positional information
3. A stack of decoder layers
4. A final linear layer to vocabulary logits

Each decoder layer contains:

1. Masked multi-head self-attention
2. Add and LayerNorm
3. Cross-attention over encoder outputs
4. Add and LayerNorm
5. Position-wise feed-forward network
6. Add and LayerNorm

In compact form:

```text
y
-> masked self-attention
-> residual connection + LayerNorm
-> cross-attention to encoder output
-> residual connection + LayerNorm
-> feed-forward network
-> residual connection + LayerNorm
-> vocabulary logits
```

![Transformer decoder architecture](assets/transformer-decoder.svg)

## Target Embeddings and Positions

Target token ids are first converted into embeddings:

$$
E_y = \operatorname{Embedding}(y)
$$

Then positional information is added:

$$
Y = E_y + P_y
$$

This gives the decoder both token identity and token order.

During training, the decoder usually receives the target sequence shifted right:

```text
decoder input:  <bos> I like cats
expected output: I like cats <eos>
```

This is teacher forcing.

## Masked Self-Attention

The first sublayer is masked self-attention.

In decoder self-attention:

```text
Q, K, and V come from the target sequence
```

But the decoder must not see future target tokens. When predicting token $y_u$, it can only attend to:

$$
y_1, y_2, \ldots, y_{u-1}
$$

and sometimes its current input position during parallel training.

This is enforced with a causal mask:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

Without this mask, the decoder could cheat during training by looking at the correct future tokens.

## Cross-Attention

The second attention sublayer is cross-attention.

In cross-attention:

```text
Q comes from the decoder
K and V come from the encoder
```

The decoder query represents what the decoder needs at the current generation step. The encoder keys represent which source positions match that need. The encoder values contain the source information to retrieve.

For translation:

```text
source: я люблю кошек
partial target: I like
```

the decoder query may look for the source token that should determine the next word. It may attend strongly to the encoder output for `кошек`, then use that information to predict `cats`.

Cross-attention is what connects the decoder to the encoder.

## Feed-Forward Network

After cross-attention, each token representation goes through the same feed-forward network:

$$
\operatorname{FFN}(z)
=
W_2 \sigma(W_1 z + b_1) + b_2
$$

This is applied independently at each target position.

Attention mixes information across positions. The feed-forward network transforms each position's representation.

## Residual Connections and LayerNorm

Each sublayer is wrapped with residual addition and LayerNorm.

For post-norm:

$$
Y_1 = \operatorname{LayerNorm}(Y + \operatorname{MaskedSelfAttention}(Y))
$$

$$
Y_2 = \operatorname{LayerNorm}(Y_1 + \operatorname{CrossAttention}(Y_1, H))
$$

$$
Y_3 = \operatorname{LayerNorm}(Y_2 + \operatorname{FFN}(Y_2))
$$

The addition is element-wise, not concatenation. The sublayer output must have the same shape as the residual input:

```text
(batch_size, target_length, d_model)
```

## Final Vocabulary Projection

The decoder output is projected to vocabulary size:

$$
\text{logits} = Y_3 W_{\text{vocab}} + b_{\text{vocab}}
$$

If:

```text
Y_3 shape = (batch_size, target_length, d_model)
```

then:

```text
logits shape = (batch_size, target_length, vocab_size)
```

A softmax converts logits into next-token probabilities.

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


class TransformerDecoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, feedforward_dim, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(model_dim, num_heads)
        self.cross_attention = MultiHeadAttention(model_dim, num_heads)

        self.self_attention_norm = nn.LayerNorm(model_dim)
        self.cross_attention_norm = nn.LayerNorm(model_dim)
        self.feedforward_norm = nn.LayerNorm(model_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, model_dim),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, target_mask=None, source_mask=None):
        self_attention_output, self_attention_weights = self.self_attention(
            x,
            x,
            x,
            target_mask,
        )
        x = self.self_attention_norm(x + self.dropout(self_attention_output))

        cross_attention_output, cross_attention_weights = self.cross_attention(
            x,
            encoder_output,
            encoder_output,
            source_mask,
        )
        x = self.cross_attention_norm(x + self.dropout(cross_attention_output))

        feedforward_output = self.feedforward(x)
        x = self.feedforward_norm(x + self.dropout(feedforward_output))

        return x, self_attention_weights, cross_attention_weights
```

This is a post-norm decoder layer. LayerNorm is applied after each residual addition.

## Mask Shapes

Masks are applied to attention scores before softmax:

```python
scores = scores.masked_fill(mask == 0, float("-inf"))
```

Positions with mask value `0` become $-\infty$. After softmax, those positions receive probability `0`, so the decoder cannot attend to them.

The target causal mask must broadcast to:

```text
(batch_size, num_heads, target_length, target_length)
```

A common causal mask shape is:

```text
(1, 1, target_length, target_length)
```

The source padding mask for cross-attention must broadcast to:

```text
(batch_size, num_heads, target_length, source_length)
```

A common source mask shape is:

```text
(batch_size, 1, 1, source_length)
```

## Training vs Inference

During training, all target positions can be processed in parallel because the causal mask prevents future leakage.

During inference, tokens are generated one by one:

```text
<bos> -> I -> like -> cats -> <eos>
```

At each step, the decoder uses its previous generated tokens and the encoder output to predict the next token.

## Decoder-Only Models

GPT-style models use Transformer decoder blocks, but without encoder cross-attention.

They keep the parts needed for language modeling:

```text
masked self-attention + feed-forward network
```

and remove the encoder-decoder part:

```text
cross-attention to encoder outputs
```

This means there is no separate source sequence and no encoder memory. The model only has one sequence: the text prefix it has seen so far.

For example:

```text
The cat sat on the
```

The decoder-only model predicts the next token from this prefix:

$$
P(x_{t+1} \mid x_1, x_2, \ldots, x_t)
$$

It still has queries, keys, and values. They all come from the same sequence:

```text
Q = prefix states
K = prefix states
V = prefix states
```

So a decoder-only model does not need $K$ and $V$ from an encoder. It creates $Q$, $K$, and $V$ from its own hidden states and uses causal self-attention:

```text
current token query -> previous token keys -> previous token values
```

The causal mask prevents each position from seeing future tokens. This lets the model train on full sequences in parallel while preserving the rule that prediction at position $t$ can only depend on positions $\leq t$.

In short:

```text
encoder-decoder model:
decoder reads source information from encoder K and V

decoder-only model:
decoder reads previous context from its own K and V
```

This is why decoder-only models are natural language models: they learn to continue text from a prefix.

## Key Takeaways

- The Transformer decoder generates output tokens autoregressively.
- Masked self-attention prevents the decoder from seeing future target tokens.
- Cross-attention lets the decoder read encoder outputs.
- In cross-attention, queries come from the decoder, while keys and values come from the encoder.
- Each decoder layer has three sublayers: masked self-attention, cross-attention, and feed-forward network.
- Decoder-only models remove cross-attention and build $Q$, $K$, and $V$ from the same prefix sequence.

## References

- Ashish Vaswani et al., "Attention Is All You Need", 2017.

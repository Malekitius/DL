# Bahdanau Attention

Bahdanau attention is an attention mechanism for encoder-decoder sequence models. It lets the decoder look at all encoder hidden states instead of relying on one fixed context vector.

The core idea is:

```text
decoder state + encoder states -> attention weights -> weighted source summary
```

This removes the main bottleneck of early Seq2Seq models: compressing the whole input sequence into one final encoder state.

## Motivation

In plain Seq2Seq, the encoder reads the full source sequence:

$$
x = (x_1, x_2, \ldots, x_T)
$$

and compresses it into one context vector:

$$
c = h_T
$$

The decoder then uses the same $c$ at every output step.

This is limiting because different output tokens often need different source tokens. For example, when translating a sentence, the decoder may need to focus on the subject while producing one word, then focus on the verb while producing another.

Bahdanau attention solves this by computing a new context vector at every decoder step.

## Encoder States

The encoder produces one hidden state per source position:

$$
h_1, h_2, \ldots, h_T
$$

Instead of keeping only the final hidden state $h_T$, attention keeps the whole sequence of encoder states:

$$
H = (h_1, h_2, \ldots, h_T)
$$

Each $h_t$ contains information about source token $x_t$ and its surrounding context.

## Decoder Query

At decoder step $u$, the decoder has a previous hidden state:

$$
s_{u-1}
$$

This state represents what the decoder has generated so far.

Bahdanau attention asks:

```text
Given the current decoder state, which encoder positions are most relevant now?
```

The decoder state acts like a query. The encoder states act like memory.

## Alignment Scores

For each source position $t$, Bahdanau attention computes an alignment score:

$$
e_{u,t}
=
v_a^\top
\tanh(W_s s_{u-1} + W_h h_t + b_a)
$$

where:

- $s_{u-1}$ is the previous decoder hidden state.
- $h_t$ is the encoder hidden state at source position $t$.
- $W_s$, $W_h$, $b_a$, and $v_a$ are learned parameters.
- $e_{u,t}$ is a scalar score measuring how relevant source position $t$ is at decoder step $u$.

This is called additive attention because the decoder state and encoder state are projected, added, passed through $\tanh$, and then scored.

## Attention Weights

The raw scores are converted into probabilities with softmax:

$$
\alpha_{u,t}
=
\frac{\exp(e_{u,t})}
{\sum_{k=1}^{T} \exp(e_{u,k})}
$$

The weights sum to one:

$$
\sum_{t=1}^{T} \alpha_{u,t} = 1
$$

If $\alpha_{u,t}$ is large, the decoder is paying more attention to source position $t$.

## Context Vector

The context vector for decoder step $u$ is a weighted sum of encoder states:

$$
c_u
=
\sum_{t=1}^{T}
\alpha_{u,t} h_t
$$

This means the decoder receives a different source summary at each output step.

In plain Seq2Seq:

$$
c = h_T
$$

In attention-based Seq2Seq:

$$
c_u = \sum_{t=1}^{T} \alpha_{u,t} h_t
$$

The context is no longer fixed. It changes depending on what the decoder is currently trying to generate.

## Decoder Step

The decoder uses the previous target token, previous decoder state, and attention context:

$$
s_u = f_{\text{dec}}(y_{u-1}, s_{u-1}, c_u)
$$

Then it predicts the next token:

$$
P(y_u \mid y_{<u}, x)
=
\operatorname{softmax}(W_o[s_u; c_u] + b_o)
$$

The notation $[s_u; c_u]$ means concatenation.

## Minimal PyTorch Implementation

```python
import torch
from torch import nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim, attention_dim):
        super().__init__()
        self.encoder_projection = nn.Linear(encoder_hidden_dim, attention_dim)
        self.decoder_projection = nn.Linear(decoder_hidden_dim, attention_dim)
        self.score_projection = nn.Linear(attention_dim, 1)

    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        decoder_hidden = decoder_hidden[-1]
        decoder_hidden = decoder_hidden.unsqueeze(1)

        encoder_features = self.encoder_projection(encoder_outputs)
        decoder_features = self.decoder_projection(decoder_hidden)

        scores = self.score_projection(
            torch.tanh(encoder_features + decoder_features)
        ).squeeze(-1)

        if src_mask is not None:
            scores = scores.masked_fill(src_mask == 0, float("-inf"))

        attention_weights = F.softmax(scores, dim=1)

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs,
        )

        return context, attention_weights
```

Expected shapes:

| Tensor | Shape |
| --- | --- |
| `encoder_outputs` | `(batch_size, source_length, encoder_hidden_dim)` |
| `decoder_hidden` | `(num_layers, batch_size, decoder_hidden_dim)` |
| `scores` | `(batch_size, source_length)` |
| `attention_weights` | `(batch_size, source_length)` |
| `context` | `(batch_size, 1, encoder_hidden_dim)` |

The mask is used to ignore `<pad>` tokens. Without masking, the decoder could assign attention probability to padding positions.

## Decoder With Attention

```python
class AttentionDecoder(nn.Module):
    def __init__(self, tgt_vocab_size, emb_dim, encoder_hidden_dim, decoder_hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(tgt_vocab_size, emb_dim)
        self.attention = BahdanauAttention(
            encoder_hidden_dim=encoder_hidden_dim,
            decoder_hidden_dim=decoder_hidden_dim,
            attention_dim=decoder_hidden_dim,
        )
        self.rnn = nn.GRU(
            emb_dim + encoder_hidden_dim,
            decoder_hidden_dim,
            batch_first=True,
        )
        self.output_layer = nn.Linear(
            decoder_hidden_dim + encoder_hidden_dim,
            tgt_vocab_size,
        )

    def forward(self, prev_tokens, decoder_hidden, encoder_outputs, src_mask=None):
        embedded = self.embedding(prev_tokens)
        context, attention_weights = self.attention(
            decoder_hidden,
            encoder_outputs,
            src_mask,
        )

        rnn_input = torch.cat([embedded, context], dim=-1)
        rnn_output, decoder_hidden = self.rnn(rnn_input, decoder_hidden)

        output_features = torch.cat([rnn_output, context], dim=-1)
        logits = self.output_layer(output_features)

        return logits, decoder_hidden, attention_weights
```

At each step, this decoder:

1. Embeds the previous target token.
2. Computes attention weights over all encoder states.
3. Builds the context vector as a weighted sum.
4. Feeds the token embedding and context into the GRU.
5. Predicts the next token.

## Why It Helped

Bahdanau attention improved Seq2Seq models because it gave the decoder direct access to all encoder states.

This has several benefits:

- The encoder no longer has to compress all information into one vector.
- The decoder can focus on different source positions at different output steps.
- Attention weights can be inspected as a soft alignment between source and target tokens.
- Long source sequences become easier to handle.

## Bahdanau vs Dot-Product Attention

Bahdanau attention uses a small neural network to compute scores:

$$
e_{u,t}
=
v_a^\top
\tanh(W_s s_{u-1} + W_h h_t + b_a)
$$

Dot-product attention computes scores with a vector dot product:

$$
e_{u,t} = q_u^\top k_t
$$

Bahdanau attention is additive. Dot-product attention is multiplicative. Transformers use scaled dot-product attention, which is faster to parallelize on modern hardware.

## Limitations

- RNN-based Bahdanau attention still decodes sequentially.
- Attention over long inputs costs more memory and compute than using one fixed vector.
- It improves the Seq2Seq bottleneck but does not solve the limited parallelism of recurrent decoders.
- It was a key bridge from RNN Seq2Seq models to Transformer attention.

## Key Takeaways

- Bahdanau attention gives the decoder a different context vector at every output step.
- It computes alignment scores between the current decoder state and every encoder state.
- Softmax turns alignment scores into attention weights.
- The context vector is a weighted sum of encoder hidden states.
- Attention reduces the fixed-vector bottleneck in plain Seq2Seq and motivates modern Transformer attention.

## References

- Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", 2014.
- Kyunghyun Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", 2014.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.

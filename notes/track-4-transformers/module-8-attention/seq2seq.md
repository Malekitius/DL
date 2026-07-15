# Seq2Seq

Sequence-to-sequence, usually written as Seq2Seq, is a neural architecture for mapping one sequence into another sequence.

The core idea is:

```text
input sequence -> encoder -> context representation -> decoder -> output sequence
```

Seq2Seq was originally popularized for machine translation, where the input can be an English sentence and the output can be the corresponding French sentence. The same pattern also appears in summarization, speech recognition, dialogue systems, code generation, and other tasks where both the input and output have variable length.

## Motivation

A standard classifier maps one input to one label. A language model predicts the next token from previous tokens. Many problems require something more general:

- The input and output lengths can be different.
- Output token $y_t$ depends on previous output tokens.
- The full input sequence should influence every output token.
- The model must decide when to stop generating.

Seq2Seq handles this by splitting the problem into two parts:

1. The encoder reads the source sequence.
2. The decoder generates the target sequence autoregressively.

## Encoder-Decoder Structure

Given a source sequence:

$$
x = (x_1, x_2, \ldots, x_T)
$$

and a target sequence:

$$
y = (y_1, y_2, \ldots, y_U)
$$

the encoder produces a representation of the source:

$$
h_t = f_{\text{enc}}(x_t, h_{t-1})
$$

For a simple RNN encoder, the final hidden state is used as a fixed-size context vector:

$$
c = h_T
$$

The decoder then generates the target sequence one token at a time:

$$
s_u = f_{\text{dec}}(y_{u-1}, s_{u-1}, c)
$$

$$
o_u = W_o s_u + b_o
$$

$$
P(y_u \mid y_{<u}, x) = \operatorname{softmax}(o_u)
$$

Here:

- $h_t$ is the encoder hidden state at source position $t$.
- $s_u$ is the decoder hidden state at target position $u$.
- $c$ is the context vector summarizing the input.
- $y_{u-1}$ is the previous target token.
- $o_u$ is the logits vector for the next target token.

The decoder is autoregressive because each prediction depends on previously generated tokens.

## Special Tokens

Seq2Seq models usually add special tokens to define the generation process:

| Token | Meaning |
| --- | --- |
| `<bos>` | beginning of sequence |
| `<eos>` | end of sequence |
| `<pad>` | padding for batching |
| `<unk>` | unknown or out-of-vocabulary token |

During decoding, generation starts with `<bos>` and stops when the model produces `<eos>` or reaches a maximum length.

## Training Objective

The model is trained to maximize the probability of the correct target sequence given the source sequence:

$$
P(y \mid x)
=
\prod_{u=1}^{U}
P(y_u \mid y_{<u}, x)
$$

The negative log-likelihood loss is:

$$
L
=
-
\sum_{u=1}^{U}
\log P(y_u \mid y_{<u}, x)
$$

In practice this is implemented as cross-entropy over the target vocabulary at every decoder step.

## Teacher Forcing

During training, the decoder is often given the correct previous target token instead of its own previous prediction.

For example, when predicting $y_3$, the decoder receives the real $y_2$:

$$
P(y_3 \mid y_1, y_2, x)
$$

This is called teacher forcing. It makes training faster and more stable because the decoder learns from clean target histories.

At inference time, the correct target sequence is not available. The decoder must feed its own previous prediction back into the next step:

$$
\hat{y}_u = \arg\max_y P(y \mid \hat{y}_{<u}, x)
$$

This creates a mismatch between training and inference. If the model makes an early mistake, later predictions may be conditioned on an input pattern it rarely saw during training.

## Inference

The simplest decoding strategy is greedy decoding:

1. Encode the source sequence.
2. Initialize the decoder with `<bos>`.
3. Predict the next-token distribution.
4. Select the highest-probability token.
5. Feed that token back into the decoder.
6. Stop at `<eos>` or a maximum length.

Greedy decoding is fast, but it can miss better full sequences because the best local token is not always part of the best complete output.

Beam search keeps several partial candidates at each step. With beam width $B$, the decoder tracks the $B$ highest-scoring partial sequences and expands them until enough completed sequences are found.

## Fixed-Vector Bottleneck

The original RNN Seq2Seq architecture compresses the entire input sequence into one fixed-size vector $c$.

This is a serious limitation:

- Long inputs are hard to represent in a single vector.
- Early source tokens may be forgotten by the final encoder state.
- The decoder receives the same context vector at every output step.
- Different target positions may need different parts of the source.

For short sequences, this can work well. For long or information-dense sequences, the fixed-vector context becomes a bottleneck.

This limitation directly motivates attention.

Instead of forcing the encoder to store everything in one vector, attention lets the decoder look back at all encoder hidden states:

$$
(h_1, h_2, \ldots, h_T)
$$

At each decoder step, the model can assign different weights to different source positions.

## Minimal PyTorch Implementation

```python
import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, src_vocab_size, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(src_vocab_size, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)

    def forward(self, src_tokens):
        embedded = self.embedding(src_tokens)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden


class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(tgt_vocab_size, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, tgt_vocab_size)

    def forward(self, prev_tokens, hidden):
        embedded = self.embedding(prev_tokens)
        output, hidden = self.rnn(embedded, hidden)
        logits = self.output_layer(output)
        return logits, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, bos_token_id, eos_token_id):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def forward(self, src_tokens, tgt_tokens):
        _, hidden = self.encoder(src_tokens)

        decoder_input = tgt_tokens[:, :-1]
        expected_output = tgt_tokens[:, 1:]

        logits, _ = self.decoder(decoder_input, hidden)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            expected_output.reshape(-1),
        )

        return loss, logits

    @torch.no_grad()
    def greedy_decode(self, src_tokens, max_len):
        batch_size = src_tokens.size(0)
        device = src_tokens.device

        _, hidden = self.encoder(src_tokens)
        prev_tokens = torch.full(
            (batch_size, 1),
            self.bos_token_id,
            dtype=torch.long,
            device=device,
        )

        generated = []

        for _ in range(max_len):
            logits, hidden = self.decoder(prev_tokens, hidden)
            next_tokens = logits[:, -1:].argmax(dim=-1)
            generated.append(next_tokens)
            prev_tokens = next_tokens

            if torch.all(next_tokens == self.eos_token_id):
                break

        return torch.cat(generated, dim=1)
```

During training, `tgt_tokens[:, :-1]` feeds the correct previous target tokens into the decoder. This is teacher forcing. The model is trained to predict `tgt_tokens[:, 1:]`, which is the target sequence shifted one position to the left.

During inference, `greedy_decode` feeds the model's own previous prediction back into the decoder.

## Relationship to Attention

Seq2Seq is the setup that made attention necessary.

The encoder-decoder framework answers:

```text
How do we map one variable-length sequence to another?
```

Attention answers:

```text
How can the decoder access the most relevant source positions at each output step?
```

In attention-based Seq2Seq, the context is no longer a single fixed vector. It becomes step-dependent:

$$
c_u = \sum_{t=1}^{T} \alpha_{u,t} h_t
$$

where $\alpha_{u,t}$ is the attention weight from decoder step $u$ to source position $t$.

This allows the model to align target tokens with source tokens and reduces the pressure on the final encoder state.

## Strengths

- Handles variable-length input and output sequences.
- Separates source understanding from target generation.
- Naturally models conditional generation:

$$
P(y \mid x)
$$

- Works with RNN, LSTM, GRU, or Transformer blocks.
- Provides the foundation for attention-based translation and modern encoder-decoder Transformers.

## Limitations

- Plain RNN Seq2Seq is sequential and slow to parallelize.
- The fixed context vector creates an information bottleneck.
- Long-range dependencies are difficult without attention.
- Greedy decoding can produce locally good but globally weak sequences.
- Training with teacher forcing differs from inference with self-generated tokens.

## Key Takeaways

- Seq2Seq maps an input sequence to an output sequence using an encoder and decoder.
- The encoder summarizes the source; the decoder generates the target autoregressively.
- The training objective is the sum of next-token cross-entropy losses over the target sequence.
- Teacher forcing feeds correct previous tokens during training, but inference uses the model's own predictions.
- The fixed-vector bottleneck of early Seq2Seq models motivates Bahdanau attention and later Transformer attention.

## References

- Ilya Sutskever, Oriol Vinyals, and Quoc V. Le, "Sequence to Sequence Learning with Neural Networks", 2014.
- Kyunghyun Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", 2014.
- Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", 2014.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.

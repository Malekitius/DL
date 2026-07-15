# Vanilla RNN

A recurrent neural network (RNN) is a neural network for ordered data. It reads a sequence one element at a time and carries a hidden state forward through the sequence.

The core idea is:

```text
current input + previous hidden state -> new hidden state -> output
```

![Vanilla RNN cell](assets/rnn-cell.svg)

## Motivation

Many machine learning problems contain order:

- In language, a word depends on the words before it.
- In time series, the next value depends on previous values.
- In audio, the meaning of a sound depends on surrounding sounds.
- In sequence labeling, the label at one step can depend on nearby steps.

A standard MLP treats each input as an independent fixed-size vector. A vanilla RNN adds a learned memory vector, called the hidden state, so previous information can influence later predictions.

## Notation

For a sequence of length $T$:

- $x_t \in \mathbb{R}^{d_x}$ is the input vector at time step $t$.
- $h_t \in \mathbb{R}^{d_h}$ is the hidden state at time step $t$.
- $o_t \in \mathbb{R}^{d_y}$ is the output logits vector at time step $t$.
- $h_0$ is the initial hidden state, often initialized to zeros.

The vanilla RNN recurrence is:

$$
a_t = W_{xh}x_t + W_{hh}h_{t-1} + b_h
$$

$$
h_t = \tanh(a_t)
$$

$$
o_t = W_{hy}h_t + b_y
$$

For classification, logits are usually converted into probabilities:

$$
y_t = \operatorname{softmax}(o_t)
$$

Parameter shapes:

$$
W_{xh} \in \mathbb{R}^{d_h \times d_x}
$$

$$
W_{hh} \in \mathbb{R}^{d_h \times d_h}
$$

$$
b_h \in \mathbb{R}^{d_h}
$$

$$
W_{hy} \in \mathbb{R}^{d_y \times d_h}
$$

$$
b_y \in \mathbb{R}^{d_y}
$$

The same parameters are reused at every time step. This is what makes an RNN recurrent rather than just a separate network for every position.

## Unrolling Through Time

An RNN is often drawn as a loop, but during training it is useful to unfold the loop into a computational graph across time.

![RNN unrolled through time](assets/rnn-unrolled.svg)

The same cell is applied repeatedly:

$$
h_1 = f_\theta(x_1, h_0)
$$

$$
h_2 = f_\theta(x_2, h_1)
$$

$$
h_3 = f_\theta(x_3, h_2)
$$

$$
\cdots
$$

$$
h_T = f_\theta(x_T, h_{T-1})
$$

This lets the model process sequences of different lengths while keeping a fixed number of trainable parameters.

## Forward Pass

Given $(x_1, x_2, \ldots, x_T)$:

1. Set $h_0$, usually to the zero vector.
2. For each time step $t$, compute $h_t$ from $x_t$ and $h_{t-1}$.
3. Use either every hidden state or only the final hidden state to make predictions.

Common input-output patterns:

| Pattern | Output | Example |
| --- | --- | --- |
| Many-to-one | one output after the final input | sentiment classification |
| Many-to-many, aligned | one output per input step | part-of-speech tagging |
| Many-to-many, shifted | predict the next item at each step | language modeling |
| Encoder-style | final state summarizes the input | sequence representation |

## Loss Functions

For sequence classification, the model often uses only the final hidden state:

$$
o = W_{hy}h_T + b_y
$$

$$
y = \operatorname{softmax}(o)
$$

$$
L = \operatorname{cross\_entropy}(y, \operatorname{target})
$$

For sequence labeling or language modeling, the model predicts at each time step:

$$
L = \sum_{t=1}^{T} \operatorname{cross\_entropy}(y_t, \operatorname{target}_t)
$$

For next-token prediction:

$$
P(x_{t+1} \mid x_1, \ldots, x_t)
= \operatorname{softmax}(W_{hy}h_t + b_y)
$$

The objective is to assign high probability to the correct next token at every step.

## Backpropagation Through Time

RNNs are trained with backpropagation through time (BPTT). After unrolling, the RNN becomes a deep computational graph where depth corresponds to sequence length.

The gradient from a late loss to an early hidden state contains repeated products of recurrent derivatives:

$$
\frac{\partial L}{\partial h_t}
\text{ depends on products of }
\frac{\partial h_k}{\partial h_{k-1}}
\text{ for } k > t
$$

This creates two classic problems:

- Vanishing gradients: repeated products shrink toward zero, so early time steps learn slowly.
- Exploding gradients: repeated products grow too large, making training unstable.

Gradient clipping helps with exploding gradients. LSTMs and GRUs were designed to reduce vanishing gradients and preserve information for longer.

## Minimal NumPy-Style Implementation

```python
def rnn_forward(xs, h0, params):
    W_xh, W_hh, b_h, W_hy, b_y = params
    h = h0
    states = []
    logits = []

    for x_t in xs:
        h = tanh(W_xh @ x_t + W_hh @ h + b_h)
        o_t = W_hy @ h + b_y
        states.append(h)
        logits.append(o_t)

    return logits, states
```

This pseudocode shows the recurrence, but a real implementation also needs batching, stable softmax/cross-entropy, parameter initialization, and the backward pass.

## Strengths

- Handles variable-length sequences.
- Shares parameters across time.
- Uses order information directly.
- Can produce one output or a sequence of outputs.

## Limitations

- Computation is sequential because $h_t$ depends on $h_{t-1}$.
- Long-range dependencies are difficult for vanilla RNNs.
- The hidden state can become a bottleneck for long sequences.
- Training can be unstable because of vanishing and exploding gradients.
- Modern sequence models usually prefer LSTMs, GRUs, or Transformers for larger tasks.

## Key Takeaways

- A vanilla RNN applies the same neural transition function at every time step.
- The hidden state is the model's learned memory.
- $W_{hh}$ controls how information is carried through time.
- BPTT trains the unrolled graph, but it also exposes gradient instability.
- RNN limitations motivate LSTMs, GRUs, attention, and Transformers.

## References

- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.
- Christopher Olah, "Understanding LSTM Networks", 2015.
- Andrej Karpathy, "The Unreasonable Effectiveness of Recurrent Neural Networks", 2015.

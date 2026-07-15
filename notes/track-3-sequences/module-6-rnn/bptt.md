# Backpropagation Through Time

Backpropagation through time (BPTT) is the training algorithm for recurrent neural networks. It applies ordinary backpropagation to an RNN after the recurrence has been unrolled across sequence positions.

The main idea is:

```text
unroll the recurrent computation -> compute losses -> backpropagate through the unrolled graph
```

![BPTT gradient flow](assets/bptt-gradient-flow.svg)

## Why BPTT Is Needed

In a vanilla RNN, the hidden state at time $t$ depends on all previous hidden states:

$$
h_t = f_\theta(x_t, h_{t-1})
$$

Because of this recurrence, a loss at a later time step can depend on parameters through many earlier applications of the same RNN cell. BPTT handles this by treating the sequence as a deep computational graph whose layers are time steps.

For a sequence of length $T$, the total loss is often:

$$
L = \sum_{t=1}^{T} L_t
$$

where each $L_t$ is the loss attached to the output at time step $t$.

## Forward Pass

For a vanilla RNN:

$$
a_t = W_{xh}x_t + W_{hh}h_{t-1} + b_h
$$

$$
h_t = \tanh(a_t)
$$

$$
o_t = W_{hy}h_t + b_y
$$

The forward pass stores intermediate values such as $x_t$, $a_t$, $h_t$, and $o_t$. These cached values are needed during the backward pass.

## Backward Pass

BPTT starts from the final loss and moves backward through time. At each step, the gradient with respect to the hidden state has two sources:

1. The local loss at the current step.
2. The future hidden state that depends on the current hidden state.

This can be written as:

$$
\frac{\partial L}{\partial h_t}
=
\frac{\partial L_t}{\partial h_t}
+
\frac{\partial L}{\partial h_{t+1}}
\frac{\partial h_{t+1}}{\partial h_t}
$$

The second term is what makes RNN training different from a feedforward network. The current hidden state affects not only the current output, but also every future hidden state.

## Parameter Gradients Are Shared Across Time

The same parameters are used at every time step, so their gradients must be accumulated across all unrolled copies.

For the input-to-hidden weights:

$$
\frac{\partial L}{\partial W_{xh}}
=
\sum_{t=1}^{T}
\frac{\partial L}{\partial a_t}
\frac{\partial a_t}{\partial W_{xh}}
$$

For the hidden-to-hidden weights:

$$
\frac{\partial L}{\partial W_{hh}}
=
\sum_{t=1}^{T}
\frac{\partial L}{\partial a_t}
\frac{\partial a_t}{\partial W_{hh}}
$$

For the output weights:

$$
\frac{\partial L}{\partial W_{hy}}
=
\sum_{t=1}^{T}
\frac{\partial L_t}{\partial o_t}
\frac{\partial o_t}{\partial W_{hy}}
$$

This summation is important: the unrolled graph has many copies of the RNN cell, but the actual model has one shared parameter set.

## Gradient Through the Recurrent Chain

For a later loss $L_T$, the gradient to an earlier hidden state $h_t$ contains a product of Jacobians:

$$
\frac{\partial L_T}{\partial h_t}
=
\frac{\partial L_T}{\partial h_T}
\prod_{k=t+1}^{T}
\frac{\partial h_k}{\partial h_{k-1}}
$$

For the vanilla RNN,

$$
\frac{\partial h_k}{\partial h_{k-1}}
=
\operatorname{diag}(1 - h_k^2)W_{hh}
$$

This repeated product explains why vanilla RNNs often struggle with long sequences:

- If the product norms shrink, gradients vanish.
- If the product norms grow, gradients explode.

## Truncated BPTT

Full BPTT over long sequences can be expensive and unstable. Truncated BPTT limits how far gradients are propagated backward.

Instead of backpropagating through all $T$ time steps, the sequence is split into shorter windows of length $K$:

$$
K \ll T
$$

The hidden state can still be carried forward between windows, but gradients are stopped at the window boundary. This reduces memory use and training cost, but it also limits how directly the model can learn long-range dependencies.

## Minimal Pseudocode

```python
def bptt(xs, targets, h0, params):
    # Forward pass: save all states needed for gradients.
    logits, states, caches = rnn_forward_with_cache(xs, h0, params)
    loss = sequence_loss(logits, targets)

    grads = zeros_like(params)
    dh_next = 0

    for t in reversed(range(len(xs))):
        dloss = loss_gradient_at_step(logits[t], targets[t])
        grads, dh_next = rnn_cell_backward(dloss, dh_next, caches[t], grads)

    return loss, grads
```

The key detail is `dh_next`: it carries gradient information from future time steps back into the current step.

## Practical Notes

- Cache all hidden states during the forward pass.
- Accumulate parameter gradients across time because weights are shared.
- Use gradient clipping to control exploding gradients.
- Use truncated BPTT when sequences are long.
- Use LSTMs, GRUs, or attention-based models when long-range dependencies dominate the task.

## Key Takeaways

- BPTT is ordinary backpropagation applied to an unrolled RNN.
- Gradients flow backward through both output connections and hidden-state connections.
- Shared RNN weights receive the sum of gradient contributions from every time step.
- Long products of recurrent Jacobians cause vanishing and exploding gradients.
- Truncated BPTT trades long-range gradient flow for lower memory and compute cost.

## References

- Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, Chapter 10: Sequence Modeling.
- Rumelhart, Hinton, and Williams, "Learning representations by back-propagating errors", 1986.
- Werbos, "Backpropagation through time: what it does and how to do it", 1990.

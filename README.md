# Deep Learning Notes

A structured learning repository for deep learning theory, architectures, and implementation practice.

The notes are written in English. The purpose of this repository is to build a precise mathematical understanding of deep learning and reinforce it with practical assignments.

## Overview

| Area | Scope |
| --- | --- |
| Main focus | Deep learning theory, computer vision, sequence models, Transformers, generative models |
| Format | Markdown notes and practical assignments |
| Language | English |
| Planned duration | 18 weeks |
| Planned notes | 67 |
| Planned practice assignments | 9 |

## Navigation

- [Track 1: Deep Learning Theory](#track-1-deep-learning-theory)
- [Track 2: Computer Vision](#track-2-computer-vision)
- [Track 3: Sequences](#track-3-sequences)
- [Track 4: Transformers](#track-4-transformers)
- [Track 5: Generative Models](#track-5-generative-models)
- [Progress Tracker](#progress-tracker)

## Repository Structure

```text
.
|-- README.md
|-- notes/
|   |-- track-1-theory/
|   |-- track-2-computer-vision/
|   |-- track-3-sequences/
|   |-- track-4-transformers/
|   `-- track-5-generative-models/
`-- practice/
    |-- track-1-theory/
    |-- track-2-computer-vision/
    |-- track-4-transformers/
    `-- track-5-generative-models/
```

## Track 1: Deep Learning Theory

**Goal:** explain neural network architectures from a mathematical point of view.

### Module 1: Neural Network Foundations

| Duration | Status |
| --- | --- |
| 2 weeks | Not started |

**Notes**

- [ ] [History of Neural Networks](notes/track-1-theory/module-1-foundations/history-of-neural-networks.md)
- [ ] [Perceptron](notes/track-1-theory/module-1-foundations/perceptron.md)
- [ ] [MLP](notes/track-1-theory/module-1-foundations/mlp.md)
- [ ] [Activation Functions](notes/track-1-theory/module-1-foundations/activation-functions.md)
- [ ] [Loss Functions](notes/track-1-theory/module-1-foundations/loss-functions.md)
- [ ] [Gradient Descent](notes/track-1-theory/module-1-foundations/gradient-descent.md)
- [ ] [SGD, Momentum, RMSProp, Adam](notes/track-1-theory/module-1-foundations/optimizers.md)

**Practice**

- [ ] [Implement an MLP in NumPy](practice/track-1-theory/module-1-foundations/mlp-numpy.md)
- [ ] [Implement Backpropagation Manually](practice/track-1-theory/module-1-foundations/manual-backpropagation.md)

### Module 2: Backpropagation and Computational Graphs

| Duration | Status |
| --- | --- |
| 2 weeks | In progress |

**Notes**

- [ ] [Computational Graphs](notes/track-1-theory/module-2-backpropagation/computational-graphs.md)
- [ ] [Chain Rule](notes/track-1-theory/module-2-backpropagation/chain-rule.md)
- [ ] [Jacobian](notes/track-1-theory/module-2-backpropagation/jacobian.md)
- [ ] [Vector-Jacobian Product](notes/track-1-theory/module-2-backpropagation/vector-jacobian-product.md)
- [ ] [Reverse Mode Automatic Differentiation](notes/track-1-theory/module-2-backpropagation/reverse-mode-ad.md)
- [ ] [Backpropagation](notes/track-1-theory/module-2-backpropagation/backpropagation.md)

**Practice**

- [ ] [Implement Mini-Autograd](practice/track-1-theory/module-2-backpropagation/mini-autograd.md)

### Module 3: Regularization and Training

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [ ] [Overfitting](notes/track-1-theory/module-3-regularization-training/overfitting.md)
- [ ] [L1 and L2 Regularization](notes/track-1-theory/module-3-regularization-training/l1-l2-regularization.md)
- [ ] [Weight Decay](notes/track-1-theory/module-3-regularization-training/weight-decay.md)
- [ ] [Dropout](notes/track-1-theory/module-3-regularization-training/dropout.md)
- [ ] [BatchNorm](notes/track-1-theory/module-3-regularization-training/batchnorm.md)
- [ ] [LayerNorm](notes/track-1-theory/module-3-regularization-training/layernorm.md)
- [ ] [Initialization](notes/track-1-theory/module-3-regularization-training/initialization.md)

## Track 2: Computer Vision

**Goal:** understand CNNs and modern computer vision architectures.

### Module 4: CNN

| Duration | Status |
| --- | --- |
| 2 weeks | Not started |

**Notes**

- [ ] [Convolution](notes/track-2-computer-vision/module-4-cnn/convolution.md)
- [ ] [Padding](notes/track-2-computer-vision/module-4-cnn/padding.md)
- [ ] [Stride](notes/track-2-computer-vision/module-4-cnn/stride.md)
- [ ] [Pooling](notes/track-2-computer-vision/module-4-cnn/pooling.md)
- [ ] [Receptive Field](notes/track-2-computer-vision/module-4-cnn/receptive-field.md)

**Practice**

- [ ] [Train a CNN on MNIST](practice/track-2-computer-vision/module-4-cnn/cnn-mnist.md)

### Module 5: Modern CNN Architectures

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [ ] [LeNet](notes/track-2-computer-vision/module-5-modern-cnns/lenet.md)
- [ ] [AlexNet](notes/track-2-computer-vision/module-5-modern-cnns/alexnet.md)
- [ ] [VGG](notes/track-2-computer-vision/module-5-modern-cnns/vgg.md)
- [ ] [ResNet](notes/track-2-computer-vision/module-5-modern-cnns/resnet.md)
- [ ] [DenseNet](notes/track-2-computer-vision/module-5-modern-cnns/densenet.md)
- [ ] [Residual Connections](notes/track-2-computer-vision/module-5-modern-cnns/residual-connections.md)

## Track 3: Sequences

**Goal:** understand why Transformers appeared.

### Module 6: RNN

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [x] [Vanilla RNN](notes/track-3-sequences/module-6-rnn/vanilla-rnn.md)
- [x] [Backpropagation Through Time](notes/track-3-sequences/module-6-rnn/bptt.md)
- [ ] [Vanishing Gradients](notes/track-3-sequences/module-6-rnn/vanishing-gradients.md)
- [ ] [Exploding Gradients](notes/track-3-sequences/module-6-rnn/exploding-gradients.md)

### Module 7: LSTM and GRU

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [ ] [LSTM](notes/track-3-sequences/module-7-lstm-gru/lstm.md)
- [ ] [Forget Gate](notes/track-3-sequences/module-7-lstm-gru/forget-gate.md)
- [ ] [Input Gate](notes/track-3-sequences/module-7-lstm-gru/input-gate.md)
- [ ] [Output Gate](notes/track-3-sequences/module-7-lstm-gru/output-gate.md)
- [ ] [GRU](notes/track-3-sequences/module-7-lstm-gru/gru.md)

## Track 4: Transformers

**Goal:** understand Attention and the full Transformer architecture deeply enough to implement and explain it.

### Module 8: Attention

| Duration | Status |
| --- | --- |
| 2 weeks | Not started |

**Notes**

- [x] [Seq2Seq](notes/track-4-transformers/module-8-attention/seq2seq.md)
- [x] [Bahdanau Attention](notes/track-4-transformers/module-8-attention/bahdanau-attention.md)
- [x] [Self-Attention](notes/track-4-transformers/module-8-attention/self-attention.md)
- [x] [Scaled Dot-Product Attention](notes/track-4-transformers/module-8-attention/scaled-dot-product-attention.md)
- [x] [Multi-Head Attention](notes/track-4-transformers/module-8-attention/multi-head-attention.md)

### Module 9: Transformer

| Duration | Status |
| --- | --- |
| 2 weeks | Not started |

**Notes**

- [x] [Encoder](notes/track-4-transformers/module-9-transformer/encoder.md)
- [x] [Decoder](notes/track-4-transformers/module-9-transformer/decoder.md)
- [x] [Positional Encoding](notes/track-4-transformers/module-9-transformer/positional-encoding.md)
- [x] [Residual Connections](notes/track-4-transformers/module-9-transformer/residual-connections.md)
- [ ] [LayerNorm](notes/track-4-transformers/module-9-transformer/layernorm.md)
- [ ] [Full Transformer Architecture](notes/track-4-transformers/module-9-transformer/full-transformer-architecture.md)
- [ ] [Modern Transformer Architectures](notes/track-4-transformers/module-9-transformer/modern-transformer-architectures.md)

**Practice**

- [ ] [Implement a Transformer in PyTorch](practice/track-4-transformers/module-9-transformer/transformer-pytorch.md)
- [ ] [Read "Attention Is All You Need"](practice/track-4-transformers/module-9-transformer/attention-is-all-you-need.md)

## Track 5: Generative Models

**Goal:** understand how neural networks learn latent representations and generate new data.

### Module 10: Autoencoders

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [ ] [Autoencoder](notes/track-5-generative-models/module-10-autoencoders/autoencoder.md)
- [ ] [Encoder, Decoder, and Bottleneck](notes/track-5-generative-models/module-10-autoencoders/encoder-decoder-bottleneck.md)
- [ ] [Reconstruction Loss](notes/track-5-generative-models/module-10-autoencoders/reconstruction-loss.md)
- [ ] [Denoising Autoencoder](notes/track-5-generative-models/module-10-autoencoders/denoising-autoencoder.md)

**Practice**

- [ ] [Train an Autoencoder on MNIST](practice/track-5-generative-models/module-10-autoencoders/autoencoder-mnist.md)

### Module 11: Variational Autoencoders

| Duration | Status |
| --- | --- |
| 1 week | Not started |

**Notes**

- [ ] [Latent Variable Models](notes/track-5-generative-models/module-11-vae/latent-variable-models.md)
- [ ] [Evidence Lower Bound](notes/track-5-generative-models/module-11-vae/elbo.md)
- [ ] [KL Divergence](notes/track-5-generative-models/module-11-vae/kl-divergence.md)
- [ ] [Reparameterization Trick](notes/track-5-generative-models/module-11-vae/reparameterization-trick.md)
- [ ] [Variational Autoencoder Architecture](notes/track-5-generative-models/module-11-vae/vae-architecture.md)

**Practice**

- [ ] [Implement a Variational Autoencoder](practice/track-5-generative-models/module-11-vae/vae-pytorch.md)

### Module 12: Diffusion Models

| Duration | Status |
| --- | --- |
| 2 weeks | Not started |

**Notes**

- [ ] [Diffusion Models Overview](notes/track-5-generative-models/module-12-diffusion/diffusion-models-overview.md)
- [ ] [Forward Diffusion Process](notes/track-5-generative-models/module-12-diffusion/forward-diffusion-process.md)
- [ ] [Reverse Denoising Process](notes/track-5-generative-models/module-12-diffusion/reverse-denoising-process.md)
- [ ] [Noise Schedules](notes/track-5-generative-models/module-12-diffusion/noise-schedules.md)
- [ ] [Denoising Diffusion Probabilistic Models](notes/track-5-generative-models/module-12-diffusion/ddpm.md)
- [ ] [Score Matching](notes/track-5-generative-models/module-12-diffusion/score-matching.md)
- [ ] [U-Net for Diffusion Models](notes/track-5-generative-models/module-12-diffusion/unet-for-diffusion.md)

**Practice**

- [ ] [Implement a Simple DDPM on MNIST](practice/track-5-generative-models/module-12-diffusion/ddpm-mnist.md)

## Progress Tracker

| Track | Modules | Notes | Practice |
| --- | ---: | ---: | ---: |
| Deep Learning Theory | 3 | 20 | 3 |
| Computer Vision | 2 | 11 | 1 |
| Sequences | 2 | 9 | 0 |
| Transformers | 2 | 11 | 2 |
| Generative Models | 3 | 16 | 3 |
| **Total** | **12** | **67** | **9** |

## Workflow

1. Create or update a note from the checklist.
2. Add math, diagrams, implementation details, and references directly inside the note.
3. Add a practical assignment when the topic needs implementation.
4. Mark completed items in this file.
5. Commit changes locally after each meaningful learning step.

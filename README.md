# Deep Learning Study Plan

This repository is a personal knowledge base for deep learning notes and practical assignments. Notes are written in English. The main goal is to build strong mathematical intuition and implementation skills for modern deep learning architectures.

## Track 1: Deep Learning Theory

**Goal:** be able to explain any neural network architecture from a mathematical point of view.

### Module 1: Neural Network Foundations

**Duration:** 2 weeks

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

**Duration:** 2 weeks

This module has already been started.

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

**Duration:** 1 week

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

**Duration:** 2 weeks

**Notes**

- [ ] [Convolution](notes/track-2-computer-vision/module-4-cnn/convolution.md)
- [ ] [Padding](notes/track-2-computer-vision/module-4-cnn/padding.md)
- [ ] [Stride](notes/track-2-computer-vision/module-4-cnn/stride.md)
- [ ] [Pooling](notes/track-2-computer-vision/module-4-cnn/pooling.md)
- [ ] [Receptive Field](notes/track-2-computer-vision/module-4-cnn/receptive-field.md)

**Practice**

- [ ] [Train a CNN on MNIST](practice/track-2-computer-vision/module-4-cnn/cnn-mnist.md)

### Module 5: Modern CNN Architectures

**Duration:** 1 week

**Notes**

- [ ] [LeNet](notes/track-2-computer-vision/module-5-modern-cnns/lenet.md)
- [ ] [AlexNet](notes/track-2-computer-vision/module-5-modern-cnns/alexnet.md)
- [ ] [VGG](notes/track-2-computer-vision/module-5-modern-cnns/vgg.md)
- [ ] [ResNet](notes/track-2-computer-vision/module-5-modern-cnns/resnet.md)
- [ ] [DenseNet](notes/track-2-computer-vision/module-5-modern-cnns/densenet.md)

**Most important concept**

- [ ] [Residual Connections](notes/track-2-computer-vision/module-5-modern-cnns/residual-connections.md)

## Track 3: Sequences

**Goal:** understand why Transformers appeared.

### Module 6: RNN

**Duration:** 1 week

**Notes**

- [ ] [Vanilla RNN](notes/track-3-sequences/module-6-rnn/vanilla-rnn.md)
- [ ] [Backpropagation Through Time](notes/track-3-sequences/module-6-rnn/bptt.md)
- [ ] [Vanishing Gradients](notes/track-3-sequences/module-6-rnn/vanishing-gradients.md)
- [ ] [Exploding Gradients](notes/track-3-sequences/module-6-rnn/exploding-gradients.md)

### Module 7: LSTM and GRU

**Duration:** 1 week

**Notes**

- [ ] [LSTM](notes/track-3-sequences/module-7-lstm-gru/lstm.md)
- [ ] [Forget Gate](notes/track-3-sequences/module-7-lstm-gru/forget-gate.md)
- [ ] [Input Gate](notes/track-3-sequences/module-7-lstm-gru/input-gate.md)
- [ ] [Output Gate](notes/track-3-sequences/module-7-lstm-gru/output-gate.md)
- [ ] [GRU](notes/track-3-sequences/module-7-lstm-gru/gru.md)

## Track 4: Transformers

This is the most important section.

### Module 8: Attention

**Duration:** 2 weeks

**Notes**

- [ ] [Seq2Seq](notes/track-4-transformers/module-8-attention/seq2seq.md)
- [ ] [Bahdanau Attention](notes/track-4-transformers/module-8-attention/bahdanau-attention.md)
- [ ] [Self-Attention](notes/track-4-transformers/module-8-attention/self-attention.md)
- [ ] [Scaled Dot-Product Attention](notes/track-4-transformers/module-8-attention/scaled-dot-product-attention.md)
- [ ] [Multi-Head Attention](notes/track-4-transformers/module-8-attention/multi-head-attention.md)

### Module 9: Transformer

**Duration:** 2 weeks

**Notes**

- [ ] [Encoder](notes/track-4-transformers/module-9-transformer/encoder.md)
- [ ] [Decoder](notes/track-4-transformers/module-9-transformer/decoder.md)
- [ ] [Positional Encoding](notes/track-4-transformers/module-9-transformer/positional-encoding.md)
- [ ] [Residual Connections](notes/track-4-transformers/module-9-transformer/residual-connections.md)
- [ ] [LayerNorm](notes/track-4-transformers/module-9-transformer/layernorm.md)
- [ ] [Full Transformer Architecture](notes/track-4-transformers/module-9-transformer/full-transformer-architecture.md)

**Practice**

- [ ] [Implement a Transformer in PyTorch](practice/track-4-transformers/module-9-transformer/transformer-pytorch.md)
- [ ] [Read "Attention Is All You Need"](practice/track-4-transformers/module-9-transformer/attention-is-all-you-need.md)

## Progress

- Total duration: 14 weeks
- Tracks: 4
- Modules: 9
- Notes planned: 52
- Practice assignments planned: 6

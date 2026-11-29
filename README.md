# Lightweight CNN-Transformer Hybrid

A lightweight hybrid image classification architecture combining Convolutional Neural Networks (CNNs) for local spatial feature extraction with a Transformer encoder block (Multi-Head Self-Attention + Feed-Forward Network) for capturing global relationships across feature tokens.

## Repository Structure

* `CNN_T_CIFAR10.ipynb` — Hybrid CNN + Transformer implementation trained and evaluated on the CIFAR-10 dataset.
* `CNN_T_brainTumor.ipynb` — Hybrid CNN + Transformer experiment applied to brain tumor image classification.
* `beta_model.keras` — Saved Keras model artifact.
* `data/` — Dataset / supporting files directory.

## Architecture Overview (`CNN_T_CIFAR10.ipynb`)

1. **Convolutional Feature Extractor:** Two `Conv2D` + `MaxPooling2D` stages (`32` and `64` filters, `3x3` kernels, `ReLU` activation) downsample `32x32x3` RGB inputs into an `8x8x64` feature map.
2. **Tokenization:** Reshapes spatial features into `64` tokens of `64` dimensions (`(batch, 64, 64)`).
3. **Transformer Block:**
   * Pre-norm `LayerNormalization` + `MultiHeadAttention` (`num_heads=4`, `key_dim=64`) with a residual connection.
   * Pre-norm `LayerNormalization` + 2-layer feed-forward network (`Dense(128, relu)` -> `Dense(64)`) with a residual connection.
4. **Classification Head:** `GlobalAveragePooling1D` -> `Dense(128, relu)` -> `Dense(10, softmax)` trained with `Adam(1e-4)` and `categorical_crossentropy`.

## Getting Started

### Prerequisites

* Python 3.12+
* TensorFlow / Keras (`tensorflow`)
* NumPy

Install dependencies:

```bash
pip install tensorflow numpy jupyter

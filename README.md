<div align="center">

# 🌫️ DDPM from Scratch: Generating MNIST Digits from Noise

**A denoising diffusion probabilistic model with a time-conditioned U-Net, implemented in PyTorch**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SaadOsama10/ddpm-diffusion-mnist/blob/main/DDPM_MNIST.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-Tesla_T4-76B900?style=flat&logo=nvidia&logoColor=white)

<img src="assets/denoising_steps.png" width="95%" alt="Reverse diffusion from pure noise to a digit"/>

<sub>One sample during reverse diffusion: pure noise at t = 900 becomes a clear “8” by t = 0.</sub>

</div>

## Overview

A diffusion model learns to **undo noise**. During training, Gaussian noise is added to an image at a random timestep *t* (out of 1,000), and a U-Net learns to predict that noise. To generate, the model starts from pure noise and removes a little predicted noise at every step, 1,000 times, until a digit appears.

The implementation follows Muhammad Ardi Putra's walkthrough *[The Art of Noise](https://towardsdatascience.com/the-art-of-noise/)* (Towards Data Science, 2025), with engineering changes for reproducible, measurable runs:

- ✅ Full seeding (Python, NumPy, PyTorch CPU/CUDA, data loader) for reproducible training and sampling
- ✅ A checkpoint after every epoch, with **automatic resume** after a Colab disconnect
- ✅ CUDA-synchronized timing, plus per-epoch loss and time logs
- ✅ Sampling that tracks intermediate predictions and is verified bit-for-bit against a reloaded checkpoint

## 🏗️ Model

| Component | Details |
|---|---|
| Noise schedule | Linear β from 1e-4 to 0.02, **T = 1,000** steps |
| Time embedding | Sinusoidal, 32 dims, added inside every DoubleConv block |
| Network | U-Net 28×28 → 14×14 → 7×7 → 14×14 → 28×28 with skip connections, **1.88 M parameters** |
| Training | MNIST (60,000 images scaled to [-1, 1]), MSE on noise, Adam (lr 1e-3), batch 2, 10 epochs |

## 📊 Results

| Metric | Value |
|---|---|
| Mean MSE loss | **0.03828 → 0.02532** (epoch 1 → 10) |
| Training time | 49.8 min on a Tesla T4 (≈ 5 min/epoch) |
| Sampling 64 images (1,000 steps) | ≈ 10.5 s |

<p align="center">
  <img src="assets/samples_epoch1_vs_epoch10.png" width="80%" alt="Samples at epoch 1 vs epoch 10"/>
  <br><sub>The same starting noise decoded by the epoch-1 and epoch-10 checkpoints. Strokes become thinner, connected and more digit-like.</sub>
</p>

<p align="center">
  <img src="assets/loss_curve.png" width="55%" alt="Training loss curve"/>
</p>

**Observations** (full write-up in [`observations.txt`](observations.txt)):
- Most of the loss drop happens in the first 2 epochs, and later epochs give smaller gains.
- Lower loss did **not** improve every sample: some positions stayed ambiguous at epoch 10. The loss measures noise prediction at random timesteps, not image quality.
- A digit first becomes recognizable only near t = 100. Most of the visible structure forms in the last steps.

## 🚀 Generate digits without training

The trained weights are included (`checkpoints/epoch_10.pt`, 22 MB).

1. Open the notebook in Colab with a GPU runtime (badge above).
2. Run the setup and model-definition sections, then **Section 23**, which loads `epoch_10.pt` and samples 64 new digits in about 10 seconds.

## 📁 Repository

```
├── DDPM_MNIST.ipynb          # model, training, sampling, figures and analysis
├── checkpoints/epoch_10.pt   # trained U-Net weights (epoch 10)
├── observations.txt          # written analysis of the results
└── assets/                   # figures used in this README
```

---

<sub>Deep Learning course homework · Fatih Sultan Mehmet Vakıf University · Fall 2026</sub>

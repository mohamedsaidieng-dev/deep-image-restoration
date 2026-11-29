# Deep Image Restoration
Comparative benchmark, cross-domain evaluation and structure-aware learning using PyTorch.

## Overview
This exploratory, AI-assisted student portfolio project compares classical restoration methods with compact DnCNN-style and U-Net models. It investigates synthetic-to-natural domain shift and whether a gradient penalty improves structural fidelity. It is not a validated microscopy or real sensor restoration system.

## Reproduce
Run the notebooks in order using a Colab GPU. Phase 1 saves checkpoints to Google Drive for phase 2. Phase 3 is independent. BSD500 is downloaded from its original academic host; consult its usage terms before redistribution.

| Experiment | Notebook |
|---|---|
| Synthetic Gaussian denoising | [Colab](https://colab.research.google.com/github/mohamedsaidieng-dev/deep-image-restoration/blob/main/notebooks/benchmark.ipynb) |
| BSD500 cross-domain evaluation | [Colab](https://colab.research.google.com/github/mohamedsaidieng-dev/deep-image-restoration/blob/main/notebooks/natural_benchmark.ipynb) |
| Multi-degradation and ablation | [Colab](https://colab.research.google.com/github/mohamedsaidieng-dev/deep-image-restoration/blob/main/notebooks/multidegradation_ablation.ipynb) |

## Method
- Classical baselines: Gaussian, median, Wiener and non-local means; degradation-specific baselines in phase 3.
- Compact DnCNN-style residual CNN and U-Net with skip connections.
- Synthetic split: 1500 training, 200 validation and 300 test images.
- BSD500 official image-level split: 200 train, 100 validation, 200 test; 3200 training patches, 128x128 center crops for evaluation.
- Metrics: mean per-image PSNR (dB), SSIM, RMSE and Sobel gradient MAE.
- Adam, learning rate 0.001, batch size 32; 10 epochs in phase 1, 15 in phases 2 and 3; checkpoint selection by validation L1.

## Measured results
10,700 method-image evaluations across three experiments (not 10,700 unique images).

| Experiment | Input PSNR | Restored PSNR | Input SSIM | Restored SSIM |
|---|---:|---:|---:|---:|
| Synthetic, Gaussian sigma 50, U-Net | 15.09 | 25.67 | 0.2574 | 0.7510 |
| BSD500, Gaussian sigma 50, U-Net | 14.87 | 24.00 | 0.2686 | 0.6428 |
| BSD500, mixed blur/noise, U-Net L1 | 18.69 | 23.62 | 0.2877 | 0.6225 |

On natural images at sigma 15, NLM achieves 29.36 dB, outperforming the learned models in PSNR. Natural-image training improves U-Net PSNR relative to synthetic-only training by 2.43, 1.50 and 0.91 dB at sigma 15, 25 and 50 respectively.

### Gradient-loss ablation
Same U-Net, training data, initialization seed and training budget; compare L1 with L1 + 0.5 times finite-difference gradient L1.

| Degradation | Standard PSNR | Gradient PSNR | Standard SSIM | Gradient SSIM |
|---|---:|---:|---:|---:|
| Gaussian | 26.58 | 26.63 | 0.7731 | 0.7660 |
| Poisson | 26.06 | 26.02 | 0.7577 | 0.7510 |
| Blur | 26.13 | 25.74 | 0.7957 | 0.7716 |
| Mixed | 23.62 | 23.53 | 0.6225 | 0.6130 |

The gradient penalty did not improve SSIM or Sobel gradient MAE in any tested scenario. The hypothesis is not supported at this weight and training budget. Paired bootstrap intervals quantify test-image variability, not training-seed variability.

## Limitations
Simulated degradations, grayscale crops, one training seed, one nonzero gradient weight, fixed classical baseline settings and no independent real sensor validation. Cross-domain comparison also changes training budget and dataset size, so domain shift is not isolated causally. Results are exploratory and not state of the art. AI-assisted implementation and documentation; experiments executed in Colab.

## References
- [BSD500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
- [DnCNN paper](https://arxiv.org/abs/1608.03981)
- [U-Net paper](https://arxiv.org/abs/1505.04597)
- [Source code](src/restoration.py)

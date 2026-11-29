# Experimental protocol

Status: planned; no measured results yet.

Objective: compare classical filters and compact neural networks on grayscale image restoration under simulated degradations.

Phase 1: synthetic 64x64 images with randomized shapes and textures; disjoint seeds for train, validation and test. Gaussian noise at sigma 15, 25 and 50 on the 0–255 scale. Compare noisy input, Gaussian, median, Wiener, non-local means, compact DnCNN-style residual CNN and compact U-Net. Use identical test pairs for every method. Report mean PSNR, SSIM, RMSE and Sobel gradient MAE. Tune models on validation only. Phase 2: evaluate on independent natural images and additional degradation types. Synthetic results are not evidence of real-world or microscopy performance.

Use fixed random seeds, record hyperparameters and publish actual outputs. AI-assisted implementation; review and verify before reporting results.

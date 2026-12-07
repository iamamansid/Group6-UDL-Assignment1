# ZG533 Assignment 1 — Task 3: MNIST half — Results

**Group 6** — Aman Siddiqui (MNIST half) + Jyoti Mistry (CIFAR-10 half) | Task 3: deep
convolutional autoencoder, 28-dim latent space, 4 marks. Notebook executed 6 Dec 2026.

## Agreed architecture (identical for both halves, confirmed by Jyoti 6 Dec 2026)

- **Input:** MNIST from Keras, 28×28×1 grayscale, pixels scaled 0–1.
  Keras ships 60,000 train / 10,000 test; the first **50,000** train images were used
  to match the assignment's 50,000 / 10,000 split per dataset.
- **Encoder:** Conv2D 32 filters, 3×3, ReLU, same padding → MaxPool 2×2 →
  Conv2D 64 filters, 3×3, ReLU, same padding → MaxPool 2×2 → Flatten →
  Dense 28 (the latent space).
- **Decoder:** Dense 7×7×64, ReLU → Reshape 7×7×64 → Conv2DTranspose 64, 3×3,
  stride 2, ReLU, same padding → Conv2DTranspose 32, 3×3, stride 2, ReLU,
  same padding → Conv2D 1 filter, 3×3, sigmoid → output 28×28×1.
- **Training:** MSE loss, Adam optimiser, **20 epochs**, batch size 128.
  Seeds fixed (`numpy` + `tensorflow`, both 42) so the run is reproducible.

## Results (MNIST)

| Metric | Value |
|---|---|
| Training time (CPU, 20 epochs) | **990.0 s (16.5 min)** |
| Final train loss (MSE) | 0.00375 |
| Final validation loss (MSE) | 0.00397 |
| **Mean PSNR, 10 test reconstructions** | **26.02 dB** (range 22.15–30.96 dB) |
| **5-fold CV accuracy** (logistic regression on 28-dim latent, train set) | **0.9267 ± 0.0029** (folds: 0.9294, 0.9260, 0.9307, 0.9240, 0.9236) |
| Test accuracy (logistic regression on 28-dim latent, fit on train) | 0.9381 |

Per-image PSNR (dB) for the 10 reconstructions (test indices 859, 7733, 891, 6541,
4386, 4327, 6972, 941, 2014, 8582 — drawn with `numpy.random.default_rng(42)`):
26.86, 26.30, 22.15, 24.71, 30.96, 23.82, 23.87, 27.80, 28.30, 25.45.

## Files (this folder)

- `Task3_MNIST.ipynb` — the executed notebook (15 cells, 0 errors).
- `task3_mnist_recon_01.png` … `task3_mnist_recon_10.png` — the 10 reconstructions,
  each original (left) vs reconstruction (right) with its PSNR. For Task 4.
- `task3_mnist_recon_grid.png` — overview grid, all 10 originals vs reconstructions.
- `task3_mnist_results.json` — the numbers above in machine-readable form.

## How to reproduce

1. Python 3.12 virtualenv with `tensorflow` 2.22.0 (CPU), `scikit-learn` 1.9.1,
   `matplotlib` (this run used `~/workspace/zg533-task3-venv`, kernel `zg533-task3`).
   MNIST downloads itself from Keras on first run (`~/.keras/datasets/mnist.npz`).
2. From this folder, run:
   `jupyter nbconvert --to notebook --execute --inplace
   --ExecutePreprocessor.kernel_name=zg533-task3 Task3_MNIST.ipynb`
3. Re-running reproduces the same numbers (fixed seeds 42); the only variance is
   run-to-run training time.

## Notes for Task 4 (Aman)

- The 10 PNGs above are the sample images Task 4 must include.
- The comparable CIFAR-10 numbers come from Jyoti's half (same architecture and
  evaluation). Expect CIFAR-10 PSNR and CV accuracy to be lower than MNIST —
  natural images are harder to reconstruct than digits.
- This is the MNIST half of Task 3 only. Tasks 1, 2 and 4 are separate deliverables.

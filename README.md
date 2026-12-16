# Gradient inversion on CIFAR-10 class pairs, with CLIP guidance

Reconstructs images from the gradients of a small CNN trained on two CIFAR-10 classes (e.g. cat vs dog), with total-variation regularisation and optional CLIP-based guidance. Sweeps over class pairs, batch sizes 1, 2, 4, 8, 16 and repetitions (Hydra multirun).

Done during a research internship at Carnegie Mellon University (summer 2025), published with permission.

## Setup and run
`uv sync`, then see `scripts/run_full_sweep.sh`.

## Results
Plots and the data behind them are in `data_output/`. "Success" is a majority vote: CLIP classifies each reconstructed image, the predictions are pooled per label within a batch, and the batch counts as a success if the pooled predictions identify the two true classes. "Original" is the same test on the real images, as an upper bound.

## Limitations
- `src/inversion.py` returns SSIM values only when `wandb_log=True`; otherwise it returns 0, so best-rerun selection is meaningless without logging.
- Small CNN and 32x32 images only; no claim about real federated-learning systems.
- The sweep CSVs are not in the repo, so `scripts/v5.py` cannot be re-run from a fresh clone.
- `scripts/v2.py` to `v5.py` are successive versions of the plotting script; `v5.py` produced the committed plots.

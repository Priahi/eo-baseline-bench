# Changelog

## 0.1.0 - 2026-12-17

First public release.

- Classical baselines: constant maps, a no-change rule, a validation-tuned spectral index, L2 logistic regression, ridge regression, and a per-pixel random forest. Features for the fitted baselines are bands, normalized-difference indices, and 3x3 means.
- `CallableArm` for a model the caller trains. `TorchUNet` trains a two-level U-Net when PyTorch is installed. `TimmEncoderAdapter` and `EmbeddingAdapter` fit a pixel head on a trunk or encoder the caller supplies. No packaged arm is a frozen random filter bank or a random projection presented as a U-Net or a foundation model.
- Loaders for `.npz` archives and chip directories (NumPy and GeoTIFF) with spatial split groups.
- Multi-seed paired comparison: Wilcoxon signed-rank, sign-flip permutation, percentile bootstrap intervals, and Benjamini-Hochberg adjustment of the Wilcoxon family. Reports are Markdown, JSON, and CSV.
- `synthetic-seg`, `synthetic-spatial`, and `synthetic-change` are smoke fixtures. Scores on them are not benchmark evidence.

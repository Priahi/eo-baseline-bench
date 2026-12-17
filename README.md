# eo-baseline-bench

Paired, multi-seed evaluation for binary Earth-observation segmentation and change models. Every arm in a run shares one train, validation, and test split per seed. Thresholds are chosen on validation. Test labels are used only to score. A model is compared with the cheap baseline that had the best mean validation score.

The packaged generators `synthetic-seg`, `synthetic-spatial`, and `synthetic-change` are smoke fixtures for CI and local checks. They are not satellite scenes, and a score on them is not benchmark evidence.

Author: Parsa Riahi. Notes: [parsariahi.com](https://parsariahi.com). Repository: [Priahi/eo-baseline-bench](https://github.com/Priahi/eo-baseline-bench).

## Install

```bash
pip install eo-baseline-bench
```

Python 3.11 or newer. Optional extras:

```bash
pip install "eo-baseline-bench[torch]"    # trainable U-Net
pip install "eo-baseline-bench[timm]"     # frozen timm trunk plus a pixel head
pip install "eo-baseline-bench[geo]"      # GeoTIFF chips via tifffile
pip install "eo-baseline-bench[parquet]"  # per-seed Parquet output
```

rasterio is used for GeoTIFF when it is already installed. The `geo` extra installs tifffile, which reads the pixel array without a GDAL build.

## Quick start

Smoke check, not a benchmark:

```bash
ebb run --task synthetic-seg --arms index,logistic,rf --seeds 2 --out results
ebb board build results --out site
```

`results/report.md` and `results/summary.json` are the comparison. `results/summary.csv` is the same table. `results/per_seed.jsonl` is one row per arm and seed. `results/routing.json` is the validation-only deployment choice. With the parquet extra, the runner also writes `results/per_seed.parquet`.

## Your dataset

`.npz` archive. `images` is float `(N, H, W, C)`. `labels` is `(N, H, W)` with values 0 or 1. `images_t0` is the earlier date for a change task.

```python
import numpy as np

np.savez(
    "chips.npz",
    images=images,
    labels=labels,
    band_names=np.array(["blue", "green", "red", "nir"]),
    ids=np.array(["tile-a", "tile-b", "tile-c", "tile-d"]),
    groups=np.array(["site-1", "site-1", "site-2", "site-3"]),
    name=np.array("my-site"),
    kind=np.array("segmentation"),
    licence=np.array("CC-BY-4.0"),
    licence_note=np.array("Terms copied from the dataset you loaded."),
    description=np.array("Local chips."),
)
```

Arrays are loaded with `allow_pickle=False`.

Chip directory:

```text
dataset/images/<id>.npy
dataset/labels/<id>.npy
dataset/images_t0/<id>.npy    # optional, same ids, required for kind "change"
dataset/meta.json             # optional
dataset/groups.csv            # optional header: id,group
```

`.npy` chips are channels-last `(H, W)` or `(H, W, C)`. rasterio reads a GeoTIFF band axis directly. tifffile is the fallback: it treats the one axis of length at most 16 that is smaller than the other two as the bands, and asks for a `.npy` chip when that axis is ambiguous. `meta.json` may set `name`, `kind` (`segmentation` or `change`), `licence`, `licence_note`, `bands`, `description`, and `role`. Unknown keys are rejected.

`groups.csv` keeps every chip from one group in a single split, so a site or block does not land in both train and test. Without groups, tiles are permuted independently. That can leak spatially adjacent chips. A spatial split needs at least three groups.

```python
from eo_baseline_bench import LogisticArm, RidgeArm, SpectralIndexArm, load_chips, load_npz, run

result = run(
    load_npz("chips.npz"),
    [SpectralIndexArm(), LogisticArm(), RidgeArm()],
    seeds=(0, 1, 2, 3, 4),
)
print(result.text())
```

`load_chips("dataset")` reads a directory. `resolve_task` loads a path when it exists and otherwise builds a smoke fixture by name.

Record the dataset licence in the file. This package does not download imagery.

## Baselines

All of these are fit or tuned on the training and validation splits. None of them is a stand-in for a neural net.

| CLI name | What it fits | Declared cost |
| --- | --- | --- |
| `all-negative`, `all-positive` | Constant map | 0 |
| `persistence` | Empty change map | 0 |
| `index` | Threshold on NDVI, NDWI, NDBI, or NBR, chosen on validation. Change tasks use the absolute index difference. Bands are looked up by name. | 1 |
| `logistic` | L2 logistic regression on bands, available indices, and 3x3 means | 2 |
| `ridge` | Ridge regression on the same columns | 2 |
| `rf` | Per-pixel random forest on the same columns. Leaves are class frequencies. | 2 |

`cost` is a declared rank used only when routing breaks a tie inside the validation margin. It is not a price and not a measured runtime. `ms/tile` in the report is the measured `predict` time.

## Your model

`CallableArm` is the plug-in for a model you already train. `score_fn` returns one score per pixel. `fit_fn`, when set, sees only the batch the runner passes.

```python
from eo_baseline_bench import CallableArm, SpectralIndexArm, run

def fit(batch, seed):
    model.fit(batch, seed)

def score(batch):
    return model.predict(batch)

run(task, [SpectralIndexArm(), CallableArm(score, fit, name="mine", cost=5.0)])
```

If `module` has `eval`, it is called before scoring. If `training` is still true after that, scoring is refused.

`TorchUNet` trains a two-level U-Net on the train split for each seed, then switches to eval. The default device is CPU. A change batch stacks the two dates on the channel axis. The implementation string is `torch-unet`. This is the network trained in the run, not a published checkpoint.

```python
from eo_baseline_bench import TorchUNet, load_chips, run

run(load_chips("dataset"), [TorchUNet(epochs=8)], seeds=(0, 1))
```

The CLI name `unet` builds that class and exits with an error when PyTorch is not installed.

`EmbeddingAdapter` fits a ridge or logistic head on feature maps from an encoder you pass in. A NumPy callable takes `(N, H, W, C)` and returns `(N, H, W, D)`. A torch module takes `(N, C, H, W)` and returns `(N, D, h, w)`; smaller maps are nearest-neighbor upsampled to the chip. There is no default encoder.

```python
from eo_baseline_bench import EmbeddingAdapter

arm = EmbeddingAdapter(my_encoder, name="my-encoder", head="logistic")
```

`TimmEncoderAdapter` freezes a timm feature trunk and fits the same kind of pixel head. `pretrained` defaults to false, so the constructor does not download weights. `pretrained=True` asks timm to fetch that model's published checkpoint. `pretrained=false` in the implementation string means the trunk was not loaded from a checkpoint. The chip has to be large enough for that trunk. A heavily pooled map is upsampled back to the label grid, which repeats one vector across the chip.

```python
from eo_baseline_bench import TimmEncoderAdapter

arm = TimmEncoderAdapter("resnet18", pretrained=False)
```

There is no CLI arm named `foundation`.

## What the comparison does

For each seed the runner draws one split and reuses it for every arm. It calls `fit` on train, `select` on validation, and scores the test split once. The collapse guard runs on validation predictions. Constant baselines are exempt, because an all-negative map is a baseline rather than a failed fit.

On a class prior between 5% and 95% positive, a model is marked collapsed when the hard map is a single class, when probability scores span less than 0.05, or when the mean pixel entropy is under 0.05 bits and the mean probability is more than 0.25 away from the class prior. Non-finite scores also collapse. `--on-collapse flag` records it and continues. `--on-collapse raise` stops the run.

After all seeds:

- The selected baseline is the baseline with the best mean validation score. Declared cost, then name, breaks ties. Test scores do not pick it.
- Each model is paired with that baseline on the test metric. The report gives a one-sided Wilcoxon signed-rank p-value, a paired sign-flip permutation p-value, and a 95% percentile bootstrap interval for the mean paired difference.
- Benjamini-Hochberg adjusts the Wilcoxon p-values across the model arms in the run. The permutation p-values are not a second family.
- The headline column is descriptive: the test score is strictly above the best baseline on that same seed for at least two thirds of the seeds, and the arm did not collapse. It is not a p-value. With five seeds the bar is at least four.
- Routing picks the cheapest non-collapsed arm whose validation mean is within `--margin` (default 0.01) of the best validation mean. That answers what would be deployed. Validation scores of a tuned threshold are optimistic. Quote the test mean.

With 16 or fewer non-zero pairs, Wilcoxon and the sign-flip test are exact. Five equal positive differences have a one-sided p-value of 1/32. Read that next to the mean difference and the interval. A small p-value with a tiny interval near zero is a consistent small gap.

## Smoke fixtures

| Name | Label |
| --- | --- |
| `synthetic-seg` | `NDVI > 0.25` on generated blobs |
| `synthetic-spatial` | Laplacian of a smooth field |
| `synthetic-change` | absolute NDVI change above 0.15 inside a shifted patch |

Indices look up `blue`, `green`, `red`, `nir`, and `swir` by name. A channel order that keeps those names is the same index. A rename is a different measurement, and the index arm reports the missing band.

## Scope

Binary masks only. Metrics are intersection-over-union, F1, and pixel accuracy. The package does not download a dataset, ship foundation weights, or turn a smoke fixture into a leaderboard. A public dataset belongs in a run only after its licence is written into the manifest. `TimmEncoderAdapter(..., pretrained=True)` is the one path that downloads weights, and only when you set that flag.

## Methods

- Normalized difference, including NDVI: Rouse et al., 1974, monitoring vegetation systems in the Great Plains.
- Random forests: Breiman, Machine Learning, 2001.
- Bootstrap percentile interval: Efron, Annals of Statistics, 1979.
- Wilcoxon signed-rank: Wilcoxon, Biometrics Bulletin, 1945.
- Sign-flip randomization of paired differences.
- False discovery rate: Benjamini and Hochberg, Journal of the Royal Statistical Society B, 1995.

## Cite

Software citation is in `CITATION.cff`.

## Licence

Apache-2.0. See `LICENSE`.

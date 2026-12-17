# eo-baseline-bench

Every Earth-observation model is scored against cheap answers, on the same pixels, over several seeds.

The cheap answers are an all-negative map, an all-positive map, a spectral-index threshold tuned on validation, a per-pixel random forest, and a no-change rule for change tasks. A model has to beat those baselines on the held-out tiles. The headline is descriptive (strictly ahead on at least two thirds of the seeds). The confirmatory test is a paired Wilcoxon signed-rank test, with Benjamini-Hochberg control across the models in the run.

Write-ups and roadmap: [parsariahi.com](https://parsariahi.com)

## Headline table

Synthetic fixtures, five seeds, intersection-over-union, validation margin 0.01. `unet` is the frozen convolutional hook. `foundation` is the frozen random projection. Neither is a trained U-Net or a pretrained foundation model. `delta` is the test mean minus the validation-picked baseline.

On `synthetic-seg` the label is an NDVI cut. The index is the selected baseline (test IoU 0.994). The projection is 0.003 IoU behind it (1 of 5 seeds ahead, one-sided p 0.69). The spatial hook is 0.027 behind (0 of 5, p 1). All-negative scores 0. All-positive scores 0.317. The run routes to the index. A heavier arm is not owed a win on a ratio.

On `synthetic-spatial` the label is a Laplacian. The spatial hook reaches test IoU 0.845 against a forest at 0.474 (5 of 5 seeds, p 1/32) and is the routed arm. The per-pixel projection also wins 5 of 5 seeds against the forest, and the same minimum p-value, with a mean gap of about 0.010 IoU. Five seeds cannot separate a tiny consistent edge from a large one; read the means beside the p-value.

On `synthetic-change` the index (0.993) and the forest (1.000) both solve the fixture. Persistence, which predicts no change, scores 0. Validation saturates for the index, the forest, and both hooks, so routing breaks the tie on declared cost and keeps the index. The hooks do not beat that index on test (one-sided p 0.875 and p 1).

| Task | Arm | Test IoU | Delta vs picked baseline | Seeds ahead of best baseline | FDR p | Routed |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| synthetic-seg | index | 0.994 | 0 | 0/5 |  | yes |
| synthetic-seg | rf | 0.990 | -0.004 | 0/5 |  |  |
| synthetic-seg | foundation | 0.991 | -0.003 | 1/5 | 1 |  |
| synthetic-seg | unet | 0.967 | -0.027 | 0/5 | 1 |  |
| synthetic-spatial | unet | 0.845 | +0.371 | 5/5 | 0.031 | yes |
| synthetic-spatial | foundation | 0.484 | +0.010 | 5/5 | 0.031 |  |
| synthetic-spatial | rf | 0.474 | 0 | 0/5 |  |  |
| synthetic-spatial | index | 0.417 | -0.057 | 0/5 |  |  |
| synthetic-change | rf | 1.000 | +0.007 | 0/5 |  |  |
| synthetic-change | index | 0.993 | 0 | 0/5 |  | yes |
| synthetic-change | unet | 0.989 | -0.004 | 0/5 | 1 |  |
| synthetic-change | foundation | 0.982 | -0.011 | 0/5 | 1 |  |
| synthetic-change | persistence | 0.000 | -0.993 | 0/5 |  |  |

The picked baseline is the index on the ratio and change fixtures, and the forest on the Laplacian fixture. FDR is across the model arms of that run. With five seeds the smallest one-sided exact p-value is 1/32, so an FDR of 0.031 means "ahead on every seed," not "the gap is large."

```bash
ebb run --task synthetic-seg --arms unet,rf,index,foundation,all-negative,all-positive --seeds 5
ebb run --task synthetic-spatial --arms unet,rf,index,foundation --seeds 5
ebb run --task synthetic-change --arms unet,rf,index,persistence,foundation --seeds 5
```

## Quick start

```bash
pip install -e ".[dev]"
ebb run --task synthetic-seg --arms unet,rf,index --seeds 5
ebb board build results/ --out site/
```

```python
from eo_baseline_bench import (
    ReferenceSpatialHook,
    RandomForestArm,
    SpectralIndexArm,
    run,
    synthetic_segmentation,
)

result = run(
    synthetic_segmentation(),
    [SpectralIndexArm(), RandomForestArm(), ReferenceSpatialHook()],
    seeds=(0, 1, 2, 3, 4),
)
print(result.text())
```

`results/summary.csv` is the comparison table. `results/per_seed.jsonl` is one row per arm and seed. `results/routing.json` is the validation-only choice. With `pip install -e ".[parquet]"`, the runner also writes `results/per_seed.parquet`.

## Why baselines first

A leaderboard that only ranks large encoders cannot tell a buyer whether the encoder beat a band ratio. This harness keeps the cheap arms in the same run: one split per seed, shared by every arm, test labels untouched until the score is computed. Operating points (the index, the forest cut, a model's decision threshold) are chosen on validation. The baseline used in the paired test is the one with the best mean validation score, with declared cost then name as tie breaks. Test scores do not pick that baseline.

Routing answers a different question: what would be deployed. The routed arm is the cheapest arm whose validation mean is within `--margin` (default 0.01 IoU) of the best validation mean. Collapsed arms are not eligible. Validation scores of a tuned threshold are optimistic; the table's test mean is the number to quote.

## What the columns mean

- **test mean / std**: mean and sample standard deviation of the test metric across seeds.
- **beats best baseline**: seeds whose test score is strictly above the best baseline on that same seed.
- **two-thirds**: a model column. True when that fraction is at least 2/3 and the arm did not collapse. With five seeds this means at least four.
- **Wilcoxon p**: one-sided signed-rank p-value for a positive shift against the validation-picked baseline. Zeros are dropped. For 16 or fewer non-zero pairs the tail is exact; beyond that it is a normal approximation with the tie correction. Five equal positive differences have p = 1/32.
- **FDR p**: Benjamini-Hochberg adjusted p-value across the model arms in the run.
- **collapsed**: the validation map was degenerate. See below.
- **ms/tile**: wall time of `predict` on the test tiles, divided by the tile count. **cost** is a declared rank (0 constant, 1 index, 2 forest, 5 spatial hook, 8 foundation adapter), not a price.

## How the guard works

On a mixed class prior (between 5% and 95% positive by default) a **model** fails when any of these hold on the validation epoch:

- the hard map is a single class, or the hard positive rate is 0 or 1
- the arm emits probabilities and those probabilities span less than 0.05
- the arm emits probabilities, mean pixel entropy is under 0.05 bits, and the mean probability is more than 0.25 away from the class prior
- predictions are non-finite

The same check runs on batches of `--batch-size` tiles (default 4). By default the arm fails on a batch vote only when every batch fails, so one awkward batch does not wipe out a healthy epoch. Constant baselines are exempt: an all-negative map is a baseline, not a broken fit. `--on-collapse flag` records the failure and continues. `--on-collapse raise` stops the run.

Frozen encoders are a separate check. `FoundationAdapter` and `UNetHook` call `eval()` before scoring when the wrapped module has it. If `training` is still true, they refuse to score. Dropout and batch-norm left in train mode will not be silently averaged into the table.

## Adding a task

Implement a `Task` with a `manifest` (name, kind, licence, band names) and `split(seed) -> Split`. `Batch.images` is `(N, H, W, C)`, `labels` is `(N, H, W)` with values 0 or 1, and a change task also sets `images_t0`. The packaged tasks are generators, not redistributed satellite scenes:

| Task | Licence | Label |
| --- | --- | --- |
| `synthetic-seg` | synthetic, generated here | `NDVI > 0.25` |
| `synthetic-spatial` | synthetic, generated here | Laplacian of a smooth field |
| `synthetic-change` | synthetic, generated here | absolute NDVI change above 0.15 |

Indices look up `blue`, `green`, `red`, `nir`, and `swir` by name. A channel permutation that keeps those names is the same index. A permutation that renames them is a different measurement, and the index arm will say which band is missing.

A public dataset adapter belongs in this table only after its licence is read and recorded on the manifest. This package does not download one.

## Adding an arm

Subclass `Arm`, or use `UNetHook` and pass callables. `fit` receives the train batch. `select` receives the validation batch. `predict_scores` returns one score per pixel. The runner applies the validation threshold itself.

```python
import numpy as np
from eo_baseline_bench import SpectralIndexArm, UNetHook, run, synthetic_segmentation

def score_fn(batch):
    return batch.images[..., 3]  # the nir band, by position in this fixture

arm = UNetHook(score_fn=score_fn, name="nir-only", cost=5.0)
run(synthetic_segmentation(), [SpectralIndexArm(), arm], seeds=(0, 1, 2, 3, 4))
```

Set `kind = "baseline"` for a cheap answer that should enter the baseline pool, and `scores_are_probabilities = True` when the scores are already in `[0, 1]` and should be entropy-checked. `cost` is the routing rank: lower is cheaper.

The CLI names are `all-negative`, `all-positive`, `persistence`, `index`, `rf`, `unet`, and `foundation`. `unet` builds `ReferenceSpatialHook` (frozen random 3×3 filters, a Laplacian of each band, a ridge head). `foundation` builds `FoundationAdapter` (frozen random projection, ridge head). Pass your own module to those classes when you have one. The result file records `implementation`, so a reference hook is not reported as a trained U-Net.

## Methods

- Normalized difference, including NDVI: Rouse et al., 1974, monitoring vegetation systems in the Great Plains.
- Random forests: Breiman, Machine Learning, 2001.
- Wilcoxon signed-rank: Wilcoxon, Biometrics Bulletin, 1945.
- False discovery rate: Benjamini and Hochberg, Journal of the Royal Statistical Society B, 1995.

Related public benchmarks (geo-bench, GEO-Bench-2, PANGAEA) compare learned encoders across datasets. This package is the cheap-baseline column and the paired test, run on fixtures you can regenerate offline.

## Cite

Software citation is in `CITATION.cff`. Repository: [Priahi/eo-baseline-bench](https://github.com/Priahi/eo-baseline-bench). The project page is [parsariahi.com](https://parsariahi.com).

## Roadmap

- Adapters for public segmentation sets, each with a licence line filled from that dataset's terms.
- A documented place to hang a TorchGeo or TerraTorch backbone on `UNetHook` without a new runner.
- The same summary columns (two-thirds, Wilcoxon, FDR, collapse, milliseconds per tile) on those tasks.

## Licence

Apache-2.0. See `LICENSE`.

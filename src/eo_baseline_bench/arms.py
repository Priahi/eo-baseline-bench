"""Classical baselines and model hooks.

Baselines
    ``all-negative``, ``all-positive``, and ``persistence`` emit a fixed map.
    ``index`` tunes a normalized-difference threshold on validation.
    ``rf`` is a per-pixel random forest on bands and indices (Breiman, 2001),
    with the probability cut also chosen on validation.

Models
    ``UNetHook`` is the plug-in for a real spatial network. The CLI name
    ``unet`` builds ``ReferenceSpatialHook``: frozen 3x3 filters, a Laplacian
    of each band, and a linear head. It is a deterministic stand-in so the
    harness runs offline. It is not a trained U-Net.
    ``FoundationAdapter`` freezes an encoder and fits only a linear head.
    Before it scores, the encoder is put in eval mode. If ``training`` is
    still true, scoring is refused. The packaged encoder is a frozen random
    projection, not a geospatial foundation model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from eo_baseline_bench.indices import available_indices, design_matrix, index_image
from eo_baseline_bench.metrics import (
    METRICS,
    OperatingPoint,
    apply_operating_point,
    select_operating_point,
)
from eo_baseline_bench.types import Batch

FitFn = Callable[[Batch, int], None]
ScoreFn = Callable[[Batch], np.ndarray]


class EncoderTrainModeError(RuntimeError):
    """The frozen encoder was still in train mode when scoring was requested."""


class Arm:
    """Fit on train, choose the operating point on validation, then predict.

    Subclasses implement ``predict_scores``. ``predict`` applies the stored
    rule and refuses to run before ``select``.
    """

    name: str
    kind: str
    cost: float
    implementation: str
    scores_are_probabilities: bool

    def __init__(self, name: str, kind: str, cost: float, implementation: str) -> None:
        self.name = name
        self.kind = kind
        self.cost = cost
        self.implementation = implementation
        self.scores_are_probabilities = False
        self.reset()

    def reset(self) -> None:
        """Drop fitted state that is allowed to change across seeds.

        Frozen encoder weights are not fitted state. Subclasses that own them
        should keep those weights across ``reset``.
        """

        self._point = OperatingPoint(0.5, True, 0.0)
        self._selected = False

    def fit(self, train: Batch, seed: int) -> None:
        """Fit parameters on the training tiles. The default arm has none."""

        del train, seed

    def select(self, val: Batch, metric: str = "iou") -> None:
        """Choose the operating point on validation scores only."""

        if metric not in METRICS:
            known = ", ".join(sorted(METRICS))
            raise ValueError(f"unknown metric {metric!r}; known metrics: {known}")
        point = select_operating_point(self.predict_scores(val), val.labels, metric)
        self._point = point
        self._selected = True

    def predict_scores(self, batch: Batch) -> np.ndarray:
        """Ranking scores with the same shape as ``batch.labels``."""

        raise NotImplementedError

    def predict(self, batch: Batch) -> np.ndarray:
        """Hard 0/1 predictions using the validation operating point."""

        self._require_selected()
        return apply_operating_point(self.predict_scores(batch), self._point)

    def predict_proba(self, batch: Batch) -> np.ndarray:
        """Values in ``[0, 1]`` for the collapse guard.

        Probability arms return their scores. Other arms return the hard map,
        so a threshold rule is not passed through an arbitrary squash.
        """

        if self.scores_are_probabilities:
            return np.clip(self.predict_scores(batch), 0.0, 1.0)
        return self.predict(batch)

    @property
    def operating_point(self) -> OperatingPoint:
        self._require_selected()
        return self._point

    def _require_selected(self) -> None:
        if not self._selected:
            raise RuntimeError(f"{self.name} must be select()ed on validation before predict()")


class ConstantArm(Arm):
    """Predict a fixed value on every pixel. The rule is not retuned."""

    def __init__(self, value: float, name: str, implementation: str | None = None) -> None:
        if value not in (0.0, 1.0):
            raise ValueError("constant arms predict 0 or 1")
        super().__init__(
            name=name,
            kind="baseline",
            cost=0.0,
            implementation=implementation or f"constant-{value:.0f}",
        )
        self.value = float(value)

    def select(self, val: Batch, metric: str = "iou") -> None:
        del val, metric
        self._point = OperatingPoint(0.5, True, 0.0)
        self._selected = True

    def predict_scores(self, batch: Batch) -> np.ndarray:
        return np.full(batch.labels.shape, self.value, dtype=np.float64)

    def predict(self, batch: Batch) -> np.ndarray:
        return np.full(batch.labels.shape, self.value, dtype=np.float64)


class PersistenceArm(ConstantArm):
    """Change baseline: predict that the class persists, so the change map is empty."""

    def __init__(self) -> None:
        super().__init__(0.0, "persistence", implementation="persistence-no-change")


class SpectralIndexArm(Arm):
    """Validation-tuned threshold on a named index, or on the best available index.

    On a change batch (``images_t0`` is set) the score is the absolute index
    difference between the two dates. Band lookup is by name.
    """

    def __init__(self, index: str = "auto", name: str = "index") -> None:
        super().__init__(name=name, kind="baseline", cost=1.0, implementation="spectral-index")
        self.index_name = index
        self.chosen_index: str | None = None

    def reset(self) -> None:
        super().reset()
        self.chosen_index = None

    def select(self, val: Batch, metric: str = "iou") -> None:
        if metric not in METRICS:
            known = ", ".join(sorted(METRICS))
            raise ValueError(f"unknown metric {metric!r}; known metrics: {known}")
        candidates = self._candidates(val)
        best_score = -1.0
        best_name: str | None = None
        best_point: OperatingPoint | None = None
        for name in candidates:
            scores = self._scores(val, name)
            point = select_operating_point(scores, val.labels, metric)
            better = point.validation_score > best_score + 1e-12
            tie = abs(point.validation_score - best_score) <= 1e-12 and (
                best_name is None or name < best_name
            )
            if better or tie:
                best_score = point.validation_score
                best_name = name
                best_point = point
        if best_name is None or best_point is None:
            raise RuntimeError("spectral index selection did not produce an operating point")
        self.chosen_index = best_name
        self._point = best_point
        self._selected = True

    def predict_scores(self, batch: Batch) -> np.ndarray:
        self._require_selected()
        if self.chosen_index is None:
            raise RuntimeError(f"{self.name} has no chosen index")
        return self._scores(batch, self.chosen_index)

    def _candidates(self, batch: Batch) -> tuple[str, ...]:
        if self.index_name != "auto":
            # index_image raises with the missing band names.
            index_image(batch.images[:1], batch.band_names, self.index_name)
            return (self.index_name,)
        found = available_indices(batch.band_names)
        if not found:
            raise ValueError(
                "no normalized-difference index matches bands "
                f"{list(batch.band_names)}; expected pairs such as nir and red"
            )
        return found

    def _scores(self, batch: Batch, name: str) -> np.ndarray:
        current = index_image(batch.images, batch.band_names, name)
        if batch.images_t0 is None:
            return current
        previous = index_image(batch.images_t0, batch.band_names, name)
        return np.abs(current - previous)


@dataclass
class _Node:
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None


class RandomForestArm(Arm):
    """Per-pixel forest. Trees bootstrap rows and split on a random feature subset.

    Candidate cut points are interior percentiles of the column at that node,
    which keeps the fit small on tile-sized inputs. Leaf values are class
    frequencies, so the forest score is a probability.
    """

    def __init__(
        self,
        n_estimators: int = 9,
        max_depth: int = 6,
        min_leaf: int = 5,
        name: str = "rf",
        max_pixels: int = 8000,
    ) -> None:
        if n_estimators < 1 or max_depth < 1 or min_leaf < 1:
            raise ValueError("forest settings must be positive")
        super().__init__(name=name, kind="baseline", cost=2.0, implementation="random-forest")
        self.scores_are_probabilities = True
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_pixels = max_pixels
        self._trees: list[_Node] = []

    def reset(self) -> None:
        super().reset()
        self._trees = []

    def fit(self, train: Batch, seed: int) -> None:
        features, targets = _pixel_xy(train)
        rng = np.random.default_rng(seed)
        if features.shape[0] > self.max_pixels:
            keep = rng.choice(features.shape[0], size=self.max_pixels, replace=False)
            features = features[keep]
            targets = targets[keep]
        trees: list[_Node] = []
        row_count = features.shape[0]
        for _ in range(self.n_estimators):
            draw = rng.integers(0, row_count, size=row_count)
            trees.append(
                _fit_tree(
                    features[draw],
                    targets[draw],
                    rng,
                    depth=self.max_depth,
                    min_leaf=self.min_leaf,
                )
            )
        self._trees = trees

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if not self._trees:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        features, _targets = _pixel_xy(batch)
        total = np.zeros(features.shape[0], dtype=np.float64)
        for tree in self._trees:
            total += _predict_tree(tree, features)
        mean = total / len(self._trees)
        return mean.reshape(batch.labels.shape)


class UNetHook(Arm):
    """Spatial model supplied by the caller.

    ``score_fn`` maps a batch to scores shaped like the labels. ``fit_fn``,
    when set, sees only the batch the runner passes (the train split).
    If ``module`` has ``eval`` it is called before scoring. If ``training``
    is still true afterwards, scoring is refused.
    """

    def __init__(
        self,
        score_fn: ScoreFn,
        fit_fn: FitFn | None = None,
        module: object | None = None,
        name: str = "unet",
        cost: float = 5.0,
    ) -> None:
        super().__init__(name=name, kind="model", cost=cost, implementation="unet-hook")
        self._score_fn = score_fn
        self._fit_fn = fit_fn
        self.module = module

    def fit(self, train: Batch, seed: int) -> None:
        if self._fit_fn is not None:
            self._fit_fn(train, seed)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        _refuse_train_mode(self.module, self.name)
        scores = np.asarray(self._score_fn(batch), dtype=np.float64)
        if scores.shape != batch.labels.shape:
            raise ValueError(
                f"{self.name} score_fn returned shape {scores.shape}, labels are {batch.labels.shape}"
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"{self.name} scores must be finite")
        return scores


class ReferenceSpatialHook(Arm):
    """Offline stand-in registered as the ``unet`` arm.

    Filters are drawn once from ``encoder_seed`` and then frozen. A Laplacian
    of each band is included so the head can use local contrast. The head is
    a ridge regression refit on each training split.
    """

    def __init__(
        self,
        n_filters: int = 6,
        encoder_seed: int = 0,
        l2: float = 1e-2,
        name: str = "unet",
    ) -> None:
        if n_filters < 1:
            raise ValueError("n_filters must be positive")
        super().__init__(
            name=name,
            kind="model",
            cost=5.0,
            implementation="reference-spatial-hook",
        )
        self.n_filters = n_filters
        self.encoder_seed = encoder_seed
        self.l2 = l2
        self._kernels: np.ndarray | None = None
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._coef: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._mu = None
        self._sd = None
        self._coef = None

    def fit(self, train: Batch, seed: int) -> None:
        del seed
        channels = int(train.images.shape[-1])
        if self._kernels is None or self._kernels.shape[-1] != channels:
            self._kernels = _make_spatial_kernels(channels, self.n_filters, self.encoder_seed)
        features = _spatial_feature_table(train.images, self._kernels)
        targets = train.labels.reshape(-1).astype(np.float64)
        self._mu, self._sd, self._coef = _fit_ridge(features, targets, self.l2)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._kernels is None or self._coef is None or self._mu is None or self._sd is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        features = _spatial_feature_table(batch.images, self._kernels)
        scores = _apply_ridge(features, self._mu, self._sd, self._coef)
        return scores.reshape(batch.labels.shape)

    @property
    def kernels(self) -> np.ndarray | None:
        return None if self._kernels is None else self._kernels.copy()


class FrozenEncoder:
    """NumPy stand-in for a backbone whose weights do not train.

    ``eval`` clears ``training``. ``train`` sets it. ``FoundationAdapter``
    refuses to embed pixels when ``training`` stays true.
    """

    def __init__(self, in_dim: int, out_dim: int, seed: int = 0) -> None:
        if in_dim < 1 or out_dim < 1:
            raise ValueError("encoder dimensions must be positive")
        rng = np.random.default_rng(seed)
        self.weight = rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, out_dim))
        self.bias = np.zeros(out_dim, dtype=np.float64)
        self.training = False

    def eval(self) -> FrozenEncoder:
        self.training = False
        return self

    def train(self, mode: bool = True) -> FrozenEncoder:
        self.training = bool(mode)
        return self

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        values = np.asarray(pixels, dtype=np.float64)
        return values @ self.weight + self.bias


class FoundationAdapter(Arm):
    """Frozen encoder plus a linear head fit on the train split.

    The default encoder is a random projection created on the first ``fit``
    and then left untouched, including across ``reset``. Pass ``encoder`` to
    wrap another callable that maps ``(pixels, channels)`` to embeddings.
    """

    def __init__(
        self,
        encoder: object | None = None,
        embed_dim: int = 8,
        encoder_seed: int = 0,
        l2: float = 1e-2,
        name: str = "foundation",
    ) -> None:
        if embed_dim < 1:
            raise ValueError("embed_dim must be positive")
        super().__init__(
            name=name,
            kind="model",
            cost=8.0,
            implementation="frozen-encoder-linear-head",
        )
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.encoder_seed = encoder_seed
        self.l2 = l2
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._coef: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._mu = None
        self._sd = None
        self._coef = None

    def fit(self, train: Batch, seed: int) -> None:
        del seed
        self._ensure_encoder(train)
        features = self._embed_table(train)
        targets = train.labels.reshape(-1).astype(np.float64)
        self._mu, self._sd, self._coef = _fit_ridge(features, targets, self.l2)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._coef is None or self._mu is None or self._sd is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        features = self._embed_table(batch)
        scores = _apply_ridge(features, self._mu, self._sd, self._coef)
        return scores.reshape(batch.labels.shape)

    def _ensure_encoder(self, batch: Batch) -> None:
        if self.encoder is None:
            channels = int(batch.images.shape[-1])
            self.encoder = FrozenEncoder(channels, self.embed_dim, self.encoder_seed)

    def _embed_table(self, batch: Batch) -> np.ndarray:
        _refuse_train_mode(self.encoder, self.name)
        current = _embed_image(self.encoder, batch.images)
        if batch.images_t0 is None:
            flat = current.reshape(-1, current.shape[-1])
            return flat
        previous = _embed_image(self.encoder, batch.images_t0)
        stacked = np.concatenate((current, previous, current - previous), axis=-1)
        return stacked.reshape(-1, stacked.shape[-1])


def make_arm(name: str) -> Arm:
    """Build one packaged arm by CLI name."""

    builders: dict[str, Callable[[], Arm]] = {
        "index": SpectralIndexArm,
        "rf": RandomForestArm,
        "unet": ReferenceSpatialHook,
        "foundation": FoundationAdapter,
        "all-negative": lambda: ConstantArm(0.0, "all-negative"),
        "all-positive": lambda: ConstantArm(1.0, "all-positive"),
        "persistence": PersistenceArm,
    }
    try:
        return builders[name]()
    except KeyError as exc:
        known = ", ".join(sorted(builders))
        raise ValueError(f"unknown arm {name!r}; known arms: {known}") from exc


def _refuse_train_mode(module: object | None, arm_name: str) -> None:
    if module is None:
        return
    eval_fn = getattr(module, "eval", None)
    if callable(eval_fn):
        eval_fn()
    if bool(getattr(module, "training", False)):
        raise EncoderTrainModeError(
            f"Refusing to score {arm_name}: the frozen encoder is still in train mode. "
            "Call eval() so dropout and batch-norm do not move during a frozen run."
        )


def _pixel_xy(batch: Batch) -> tuple[np.ndarray, np.ndarray]:
    features = design_matrix(batch.images, batch.band_names, batch.images_t0)
    targets = batch.labels.reshape(-1).astype(np.float64)
    return features, targets


def _fit_tree(
    features: np.ndarray,
    targets: np.ndarray,
    rng: np.random.Generator,
    depth: int,
    min_leaf: int,
) -> _Node:
    value = float(targets.mean()) if targets.size else 0.0
    node = _Node(value=value)
    if depth == 0 or targets.size < 2 * min_leaf or float(targets.min()) == float(targets.max()):
        return node
    n_features = int(features.shape[1])
    width = max(1, int(np.ceil(np.sqrt(n_features))))
    chosen = rng.choice(n_features, size=min(width, n_features), replace=False)
    best_cost: float | None = None
    best: tuple[int, float] | None = None
    parent = targets.size
    for feature in np.asarray(chosen, dtype=int):
        column = features[:, feature]
        percentiles = np.quantile(column, (0.2, 0.4, 0.6, 0.8))
        for threshold in np.unique(percentiles):
            left = column <= threshold
            n_left = int(left.sum())
            n_right = parent - n_left
            if n_left < min_leaf or n_right < min_leaf:
                continue
            cost = n_left * _gini(targets[left]) + n_right * _gini(targets[~left])
            if best_cost is None or cost < best_cost - 1e-15:
                best_cost = cost
                best = (int(feature), float(threshold))
    if best is None:
        return node
    feature, threshold = best
    left_mask = features[:, feature] <= threshold
    node.feature = feature
    node.threshold = threshold
    node.left = _fit_tree(features[left_mask], targets[left_mask], rng, depth - 1, min_leaf)
    node.right = _fit_tree(features[~left_mask], targets[~left_mask], rng, depth - 1, min_leaf)
    return node


def _predict_tree(node: _Node, features: np.ndarray) -> np.ndarray:
    out = np.empty(features.shape[0], dtype=np.float64)

    def visit(current: _Node, index: np.ndarray) -> None:
        if index.size == 0:
            return
        if current.feature is None or current.threshold is None or current.left is None or current.right is None:
            out[index] = current.value
            return
        go_left = features[index, current.feature] <= current.threshold
        visit(current.left, index[go_left])
        visit(current.right, index[~go_left])

    visit(node, np.arange(features.shape[0]))
    return out


def _gini(targets: np.ndarray) -> float:
    proportion = float(targets.mean()) if targets.size else 0.0
    return 2.0 * proportion * (1.0 - proportion)


def _make_spatial_kernels(channels: int, n_filters: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(9.0 * channels)
    random_bank = rng.normal(0.0, scale, size=(n_filters, 3, 3, channels))
    laplacian = np.zeros((channels, 3, 3, channels), dtype=np.float64)
    for channel in range(channels):
        laplacian[channel, :, :, channel] = -1.0
        laplacian[channel, 1, 1, channel] = 8.0
    return np.concatenate((random_bank, laplacian), axis=0)


def _conv_same(images: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Reflect-padded 3x3 convolution. ``kernels`` is ``(K, 3, 3, C)``."""

    n_tiles, height, width, channels = images.shape
    k_out = int(kernels.shape[0])
    if kernels.shape != (k_out, 3, 3, channels):
        raise ValueError("kernels must have shape (K, 3, 3, C)")
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    acc = np.zeros((n_tiles, height, width, k_out), dtype=np.float64)
    for row in range(3):
        for col in range(3):
            patch = padded[:, row : row + height, col : col + width, :]
            acc += np.tensordot(patch, kernels[:, row, col, :], axes=([3], [1]))
    return acc


def _spatial_feature_table(images: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    responses = _conv_same(images, kernels)
    stacked = np.concatenate((images, responses), axis=-1)
    return stacked.reshape(-1, stacked.shape[-1])


def _embed_image(encoder: object, images: np.ndarray) -> np.ndarray:
    n_tiles, height, width, channels = images.shape
    flat = images.reshape(-1, channels)
    call = encoder if callable(encoder) else None
    if call is None:
        raise TypeError("encoder must be callable on an array of pixels")
    embedded = np.asarray(call(flat), dtype=np.float64)
    if embedded.ndim != 2 or embedded.shape[0] != flat.shape[0]:
        raise ValueError("encoder must return (n_pixels, embed_dim)")
    if not np.isfinite(embedded).all():
        raise ValueError("encoder embeddings must be finite")
    return embedded.reshape(n_tiles, height, width, embedded.shape[1])


def _fit_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = features.mean(axis=0)
    sd = features.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    scaled = (features - mu) / sd
    design = np.concatenate((scaled, np.ones((scaled.shape[0], 1))), axis=1)
    penalty = np.eye(design.shape[1]) * l2
    penalty[-1, -1] = 0.0
    gram = design.T @ design + penalty
    coef = np.linalg.lstsq(gram, design.T @ targets, rcond=None)[0]
    return mu, sd, coef


def _apply_ridge(
    features: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    scaled = (features - mu) / sd
    design = np.concatenate((scaled, np.ones((scaled.shape[0], 1))), axis=1)
    return design @ coef

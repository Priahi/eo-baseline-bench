"""Classical baselines and a callable model arm.

Baselines
    ``all-negative``, ``all-positive``, and ``persistence`` emit a fixed map.
    ``index`` tunes a normalized-difference threshold on validation.
    ``logistic`` and ``ridge`` fit on per-pixel bands, indices, and 3x3 means.
    ``rf`` is a per-pixel random forest on those same columns (Breiman, 2001).
    The probability or score cut is chosen on validation.

Models
    ``CallableArm`` runs a fit function and a score function the caller
    supplies. Optional PyTorch UNet, timm, and embedding adapters live in
    ``eo_baseline_bench.models`` and are constructed only when their
    dependencies are installed. This module does not register a frozen
    random filter bank or a random projection as a UNet or a foundation model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from eo_baseline_bench.indices import available_indices, design_matrix, index_image
from eo_baseline_bench.linear import (
    fit_logistic,
    fit_ridge,
    predict_logistic,
    predict_ridge,
    subsample_rows,
)
from eo_baseline_bench.metrics import (
    METRICS,
    OperatingPoint,
    apply_operating_point,
    select_operating_point,
)
from eo_baseline_bench.types import Batch, Kind

FitFn = Callable[[Batch, int], None]
ScoreFn = Callable[[Batch], np.ndarray]


class EncoderTrainModeError(RuntimeError):
    """A module was still in train mode when scoring was requested."""


class Arm:
    """Fit on train, choose the operating point on validation, then predict.

    Subclasses implement ``predict_scores``. ``predict`` applies the stored
    rule and refuses to run before ``select``.
    """

    name: str
    kind: Kind
    cost: float
    implementation: str
    scores_are_probabilities: bool

    def __init__(self, name: str, kind: Kind, cost: float, implementation: str) -> None:
        if kind not in ("baseline", "model"):
            raise ValueError("kind must be 'baseline' or 'model'")
        if not name or not implementation:
            raise ValueError("name and implementation must be non-empty")
        if cost < 0.0:
            raise ValueError("cost must be >= 0")
        self.name = name
        self.kind = kind
        self.cost = cost
        self.implementation = implementation
        self.scores_are_probabilities = False
        self.reset()

    def reset(self) -> None:
        """Drop fitted state that is allowed to change across seeds."""

        self._point = OperatingPoint(0.5, True, 0.0)
        self._selected = False

    def fit(self, train: Batch, seed: int) -> None:
        """Fit parameters on the training tiles. The default arm has none."""

        del train, seed

    def select(self, val: Batch, metric: str = "iou") -> None:
        """Choose the operating point on validation scores only."""

        point = select_operating_point(self.predict_scores(val), val.labels, _metric(metric))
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
        checked = _metric(metric)
        candidates = self._candidates(val)
        best_score = -1.0
        best_name: str | None = None
        best_point: OperatingPoint | None = None
        for index_name in candidates:
            scores = self._scores(val, index_name)
            point = select_operating_point(scores, val.labels, checked)
            better = point.validation_score > best_score + 1e-12
            tie = abs(point.validation_score - best_score) <= 1e-12 and (
                best_name is None or index_name < best_name
            )
            if better or tie:
                best_score = point.validation_score
                best_name = index_name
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


class _LinearPixelArm(Arm):
    """Shared train and score path for logistic and ridge pixel models."""

    def __init__(
        self,
        name: str,
        implementation: str,
        *,
        l2: float,
        max_pixels: int,
        max_iter: int | None,
    ) -> None:
        super().__init__(name=name, kind="baseline", cost=2.0, implementation=implementation)
        if max_pixels < 1:
            raise ValueError("max_pixels must be positive")
        self.l2 = l2
        self.max_pixels = max_pixels
        self.max_iter = max_iter
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._coef: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._mu = None
        self._sd = None
        self._coef = None

    def fit(self, train: Batch, seed: int) -> None:
        features, targets = _pixel_rows(train, self.max_pixels, seed)
        self._mu, self._sd, self._coef = self._fit(features, targets)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._coef is None or self._mu is None or self._sd is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        features = design_matrix(batch.images, batch.band_names, batch.images_t0)
        scores = self._predict(features, self._mu, self._sd, self._coef)
        return scores.reshape(batch.labels.shape)

    def _fit(self, features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _predict(
        self,
        features: np.ndarray,
        mu: np.ndarray,
        sd: np.ndarray,
        coef: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError


class LogisticArm(_LinearPixelArm):
    """L2 logistic regression on per-pixel bands, indices, and 3x3 means."""

    def __init__(
        self,
        l2: float = 1.0,
        max_pixels: int = 8000,
        max_iter: int = 30,
        name: str = "logistic",
    ) -> None:
        super().__init__(
            name,
            "pixel-logistic",
            l2=l2,
            max_pixels=max_pixels,
            max_iter=max_iter,
        )
        self.scores_are_probabilities = True

    def _fit(self, features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.max_iter is None:
            raise RuntimeError("logistic max_iter is missing")
        return fit_logistic(features, targets, l2=self.l2, max_iter=self.max_iter)

    def _predict(
        self,
        features: np.ndarray,
        mu: np.ndarray,
        sd: np.ndarray,
        coef: np.ndarray,
    ) -> np.ndarray:
        return predict_logistic(features, mu, sd, coef)


class RidgeArm(_LinearPixelArm):
    """Ridge regression on per-pixel bands, indices, and 3x3 means."""

    def __init__(self, l2: float = 1e-2, max_pixels: int = 8000, name: str = "ridge") -> None:
        super().__init__(name, "pixel-ridge", l2=l2, max_pixels=max_pixels, max_iter=None)

    def _fit(self, features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return fit_ridge(features, targets, l2=self.l2)

    def _predict(
        self,
        features: np.ndarray,
        mu: np.ndarray,
        sd: np.ndarray,
        coef: np.ndarray,
    ) -> np.ndarray:
        return predict_ridge(features, mu, sd, coef)


@dataclass
class _Node:
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None


class RandomForestArm(Arm):
    """Per-pixel forest. Trees bootstrap rows and split on a random feature subset.

    Features are the same pixel table as ``LogisticArm`` and ``RidgeArm``.
    Candidate cut points are interior percentiles of the column at that node.
    Leaf values are class frequencies, so the forest score is a probability.
    """

    def __init__(
        self,
        n_estimators: int = 9,
        max_depth: int = 6,
        min_leaf: int = 5,
        name: str = "rf",
        max_pixels: int = 8000,
    ) -> None:
        if n_estimators < 1 or max_depth < 1 or min_leaf < 1 or max_pixels < 1:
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
        features, targets = _pixel_rows(train, self.max_pixels, seed)
        rng = np.random.default_rng(seed)
        trees: list[_Node] = []
        row_count = features.shape[0]
        for _tree in range(self.n_estimators):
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
        features = design_matrix(batch.images, batch.band_names, batch.images_t0)
        total = np.zeros(features.shape[0], dtype=np.float64)
        for tree in self._trees:
            total += _predict_tree(tree, features)
        mean = total / len(self._trees)
        return mean.reshape(batch.labels.shape)


class CallableArm(Arm):
    """User model: ``fit_fn`` sees the train batch, ``score_fn`` returns pixel scores.

    ``score_fn`` must return an array shaped like ``batch.labels``. If
    ``module`` has ``eval``, it is called before scoring. If ``training`` is
    still true afterwards, scoring is refused.
    """

    def __init__(
        self,
        score_fn: ScoreFn,
        fit_fn: FitFn | None = None,
        *,
        module: object | None = None,
        name: str = "model",
        kind: Kind = "model",
        cost: float = 5.0,
        implementation: str = "user-callable",
        scores_are_probabilities: bool = False,
    ) -> None:
        super().__init__(name=name, kind=kind, cost=cost, implementation=implementation)
        self._score_fn = score_fn
        self._fit_fn = fit_fn
        self.module = module
        self.scores_are_probabilities = scores_are_probabilities

    def fit(self, train: Batch, seed: int) -> None:
        if self._fit_fn is not None:
            self._fit_fn(train, seed)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        refuse_train_mode(self.module, self.name)
        scores = np.asarray(self._score_fn(batch), dtype=np.float64)
        if scores.shape != batch.labels.shape:
            raise ValueError(
                f"{self.name} score_fn returned shape {scores.shape}, labels are {batch.labels.shape}"
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"{self.name} scores must be finite")
        return scores


def refuse_train_mode(module: object | None, arm_name: str) -> None:
    """Call ``eval`` when it exists, then refuse to score a module left in train mode."""

    if module is None:
        return
    eval_fn = getattr(module, "eval", None)
    if callable(eval_fn):
        eval_fn()
    if bool(getattr(module, "training", False)):
        raise EncoderTrainModeError(
            f"Refusing to score {arm_name}: the module is still in train mode. "
            "Call eval() so dropout and batch-norm do not move during scoring."
        )


def _metric(metric: str) -> str:
    if metric not in METRICS:
        known = ", ".join(sorted(METRICS))
        raise ValueError(f"unknown metric {metric!r}; known metrics: {known}")
    return metric


def _pixel_rows(batch: Batch, max_pixels: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    features = design_matrix(batch.images, batch.band_names, batch.images_t0)
    targets = batch.labels.reshape(-1).astype(np.float64)
    return subsample_rows(features, targets, max_pixels, seed)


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
        if (
            current.feature is None
            or current.threshold is None
            or current.left is None
            or current.right is None
        ):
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

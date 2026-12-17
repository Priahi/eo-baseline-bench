"""Callable hooks for a real spatial net, a timm trunk, or a caller encoder.

``TorchUNet`` is a small U-Net trained inside the run. It is not a published
checkpoint.

``TimmEncoderAdapter`` freezes a timm feature trunk and fits a pixel head.
``pretrained`` defaults to false, so constructing the arm does not download
weights. ``pretrained=True`` asks timm to fetch that model's published
checkpoint. An untrained trunk is not a foundation model.

``EmbeddingAdapter`` fits a pixel head on maps from an encoder the caller
supplies. There is no default encoder.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np

from eo_baseline_bench.arms import Arm, refuse_train_mode
from eo_baseline_bench.linear import (
    fit_logistic,
    fit_ridge,
    predict_logistic,
    predict_ridge,
    subsample_rows,
)
from eo_baseline_bench.optional import optional_module
from eo_baseline_bench.types import Batch

_MISSING = object()
_torch: Any = _MISSING
_timm: Any = _MISSING

HeadName = Literal["ridge", "logistic"]
_TORCH_HINT = 'pip install "eo-baseline-bench[torch]"'
_TIMM_HINT = 'pip install "eo-baseline-bench[timm]"'


class EmbeddingAdapter(Arm):
    """Linear or logistic head on encoder feature maps.

    A NumPy ``encoder`` takes ``(N, H, W, C)`` and returns ``(N, H, W, D)``
    aligned with the image. A torch module takes ``(N, C, H, W)`` and returns
    ``(N, D, h, w)``. Smaller maps are nearest-neighbor upsampled to the chip.
    A change batch encodes each date and concatenates the two maps with their
    difference. The head is fit on the train split only.
    """

    def __init__(
        self,
        encoder: object,
        *,
        module: object | None = None,
        name: str = "embedding",
        cost: float = 8.0,
        head: HeadName = "ridge",
        l2: float = 1e-2,
        max_pixels: int = 8000,
        max_iter: int = 30,
    ) -> None:
        if encoder is None:
            raise TypeError("EmbeddingAdapter requires an encoder")
        if head not in ("ridge", "logistic"):
            raise ValueError("head must be 'ridge' or 'logistic'")
        if max_pixels < 1 or max_iter < 1:
            raise ValueError("max_pixels and max_iter must be positive")
        super().__init__(
            name=name,
            kind="model",
            cost=cost,
            implementation="embedding-adapter",
        )
        self._encoder = encoder
        self.module = encoder if module is None and _is_torch_module(encoder) else module
        self.head: HeadName = head
        self.l2 = l2
        self.max_pixels = max_pixels
        self.max_iter = max_iter
        self.scores_are_probabilities = head == "logistic"
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._coef: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._mu = None
        self._sd = None
        self._coef = None

    def fit(self, train: Batch, seed: int) -> None:
        rows = _map_rows(self._maps(train))
        targets = train.labels.reshape(-1).astype(np.float64)
        rows, targets = subsample_rows(rows, targets, self.max_pixels, seed)
        if self.head == "logistic":
            self._mu, self._sd, self._coef = fit_logistic(
                rows, targets, l2=self.l2, max_iter=self.max_iter
            )
            return
        self._mu, self._sd, self._coef = fit_ridge(rows, targets, l2=self.l2)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._coef is None or self._mu is None or self._sd is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        rows = _map_rows(self._maps(batch))
        if self.head == "logistic":
            scores = predict_logistic(rows, self._mu, self._sd, self._coef)
        else:
            scores = predict_ridge(rows, self._mu, self._sd, self._coef)
        return scores.reshape(batch.labels.shape)

    def _maps(self, batch: Batch) -> np.ndarray:
        current = self._encode(batch.images)
        if batch.images_t0 is None:
            return current
        previous = self._encode(batch.images_t0)
        if previous.shape != current.shape:
            raise ValueError("encoder maps for the two dates must have the same shape")
        return np.concatenate((current, previous, current - previous), axis=-1)

    def _encode(self, images: np.ndarray) -> np.ndarray:
        target = self.module if self.module is not None else self._encoder
        refuse_train_mode(target, self.name)
        if _is_torch_module(self._encoder):
            return _torch_feature_map(self._encoder, images)
        encode = cast(Callable[[np.ndarray], np.ndarray], self._encoder)
        encoded = np.asarray(encode(images), dtype=np.float64)
        return _as_nhwc(encoded, images.shape)


class TimmEncoderAdapter(Arm):
    """Frozen timm feature trunk plus a pixel head fit on the train split.

    The trunk is built on the first ``fit`` and kept across ``reset``. Each
    seed refits only the head. ``pretrained=False`` does not download weights.
    """

    def __init__(
        self,
        model_name: str,
        *,
        pretrained: bool = False,
        encoder_seed: int = 0,
        name: str = "timm",
        cost: float = 8.0,
        head: HeadName = "ridge",
        l2: float = 1e-2,
        max_pixels: int = 8000,
    ) -> None:
        if not model_name or any(char.isspace() for char in model_name):
            raise ValueError("model_name must be a timm model name without whitespace")
        _require_timm()
        flag = "true" if pretrained else "false"
        super().__init__(
            name=name,
            kind="model",
            cost=cost,
            implementation=f"timm-linear-probe:{model_name}:pretrained={flag}",
        )
        self.model_name = model_name
        self.pretrained = bool(pretrained)
        self.encoder_seed = int(encoder_seed)
        self.head: HeadName = head
        self.l2 = l2
        self.max_pixels = max_pixels
        self.scores_are_probabilities = head == "logistic"
        self.module: object | None = None
        self._in_channels: int | None = None
        self._probe: EmbeddingAdapter | None = None

    def reset(self) -> None:
        super().reset()
        if self._probe is not None:
            self._probe.reset()

    def fit(self, train: Batch, seed: int) -> None:
        channels = _channel_count(train)
        if self.module is None or self._in_channels != channels:
            self.module = _build_timm(self.model_name, channels, self.pretrained, self.encoder_seed)
            self._in_channels = channels
            self._probe = EmbeddingAdapter(
                self.module,
                name=self.name,
                cost=self.cost,
                head=self.head,
                l2=self.l2,
                max_pixels=self.max_pixels,
            )
        if self._probe is None:
            raise RuntimeError(f"{self.name} has no probe")
        self._probe.fit(train, seed)

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._probe is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        return self._probe.predict_scores(batch)


class TorchUNet(Arm):
    """Train a two-level U-Net on the train split.

    The network is created again on every ``fit``, seeded by that split's
    seed, and then set to eval before scoring. The default device is CPU.
    A change batch stacks the two dates on the channel axis.
    """

    def __init__(
        self,
        *,
        epochs: int = 8,
        width: int = 8,
        lr: float = 1e-2,
        batch_tiles: int = 4,
        device: str = "cpu",
        name: str = "unet",
        cost: float = 5.0,
    ) -> None:
        if epochs < 1 or width < 1 or batch_tiles < 1:
            raise ValueError("epochs, width, and batch_tiles must be positive")
        if lr <= 0.0:
            raise ValueError("learning rate must be positive")
        if not device:
            raise ValueError("device must be non-empty")
        _require_torch()
        super().__init__(name=name, kind="model", cost=cost, implementation="torch-unet")
        self.epochs = epochs
        self.width = width
        self.lr = lr
        self.batch_tiles = batch_tiles
        self.device = device
        self.scores_are_probabilities = True
        self._model: Any = None
        self.loss_first: float | None = None
        self.loss_last: float | None = None

    def reset(self) -> None:
        super().reset()
        self._model = None
        self.loss_first = None
        self.loss_last = None

    def fit(self, train: Batch, seed: int) -> None:
        torch = _require_torch()
        torch.manual_seed(seed)
        images = _input_nchw(train)
        labels = train.labels.astype(np.float32)[:, None, :, :]
        model = _build_unet(torch, int(images.shape[1]), self.width)
        model.to(self.device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        inputs = torch.from_numpy(images).to(self.device)
        targets = torch.from_numpy(np.ascontiguousarray(labels)).to(self.device)
        count = int(inputs.shape[0])
        rng = np.random.default_rng(seed)
        first: float | None = None
        last = 0.0
        for _epoch in range(self.epochs):
            order = rng.permutation(count)
            for start in range(0, count, self.batch_tiles):
                pick = order[start : start + self.batch_tiles]
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs[pick])
                loss = loss_fn(logits, targets[pick])
                loss.backward()
                optimizer.step()
                value = float(loss.detach().cpu())
                if first is None:
                    first = value
                last = value
        if first is None or not np.isfinite(first) or not np.isfinite(last):
            raise RuntimeError(f"{self.name} training loss was not finite")
        self.loss_first = first
        self.loss_last = last
        model.eval()
        self._model = model

    def predict_scores(self, batch: Batch) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_scores()")
        refuse_train_mode(self._model, self.name)
        torch = _require_torch()
        images = _input_nchw(batch)
        self._model.eval()
        with torch.no_grad():
            logits = self._model(torch.from_numpy(images).to(self.device))
            probability = torch.sigmoid(logits)
        scores = np.asarray(probability[:, 0].detach().cpu().numpy(), dtype=np.float64)
        if scores.shape != batch.labels.shape:
            raise ValueError(
                f"{self.name} returned shape {scores.shape}, labels are {batch.labels.shape}"
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"{self.name} scores must be finite")
        return scores


def _require_torch() -> Any:
    global _torch
    if _torch is _MISSING:
        _torch = optional_module("torch")
    if _torch is None:
        raise ImportError(f"This arm needs PyTorch. Install it with {_TORCH_HINT}.")
    return _torch


def _require_timm() -> Any:
    global _timm
    _require_torch()
    if _timm is _MISSING:
        _timm = optional_module("timm")
    if _timm is None:
        raise ImportError(
            f"TimmEncoderAdapter needs timm and PyTorch. Install them with {_TIMM_HINT}."
        )
    return _timm


def _is_torch_module(encoder: object) -> bool:
    return (
        callable(getattr(encoder, "parameters", None))
        and callable(getattr(encoder, "forward", None))
        and callable(getattr(encoder, "eval", None))
    )


def _channel_count(batch: Batch) -> int:
    return int(batch.images.shape[-1])


def _input_nchw(batch: Batch) -> np.ndarray:
    images = batch.images
    if batch.images_t0 is not None:
        images = np.concatenate((batch.images_t0, images), axis=-1)
    return np.transpose(images, (0, 3, 1, 2)).astype(np.float32, copy=False)


def _as_nhwc(encoded: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray:
    tiles, height, width, _channels = image_shape
    if encoded.ndim == 4 and encoded.shape[:3] == (tiles, height, width):
        if not np.isfinite(encoded).all():
            raise ValueError("encoder embeddings must be finite")
        return encoded
    raise ValueError(
        "encoder must return (N, H, W, D) aligned with the image, "
        f"got {encoded.shape} for an image of shape {image_shape}"
    )


def _torch_feature_map(module: object, images: np.ndarray) -> np.ndarray:
    torch = _require_torch()
    tensor = torch.from_numpy(np.transpose(images, (0, 3, 1, 2)).astype(np.float32, copy=False))
    refuse_train_mode(module, "embedding")
    with torch.no_grad():
        forward = cast(Callable[[Any], Any], module)
        output = forward(tensor)
    array = np.asarray(output.detach().cpu().numpy(), dtype=np.float64)
    if array.ndim != 4:
        raise ValueError(
            "a torch encoder must return a feature map of shape (N, D, h, w), "
            f"got {array.shape}"
        )
    _tiles, _depth, _feat_h, _feat_w = array.shape
    height = int(images.shape[1])
    width = int(images.shape[2])
    if array.shape[0] != images.shape[0]:
        raise ValueError("torch encoder batch axis does not match the image")
    if (array.shape[2], array.shape[3]) != (height, width):
        array = _nearest_upsample(array, height, width)
    moved = np.transpose(array, (0, 2, 3, 1))
    if not np.isfinite(moved).all():
        raise ValueError("encoder embeddings must be finite")
    return moved


def _nearest_upsample(nchw: np.ndarray, height: int, width: int) -> np.ndarray:
    feat_h = int(nchw.shape[2])
    feat_w = int(nchw.shape[3])
    if feat_h < 1 or feat_w < 1:
        raise ValueError("encoder feature map is empty")
    rows = np.minimum((np.arange(height) * feat_h) // height, feat_h - 1)
    cols = np.minimum((np.arange(width) * feat_w) // width, feat_w - 1)
    return nchw[:, :, rows][:, :, :, cols]


def _map_rows(maps: np.ndarray) -> np.ndarray:
    return maps.reshape(-1, maps.shape[-1])


def _build_unet(torch: Any, in_channels: int, width: int) -> Any:
    nn = torch.nn

    class _Block(nn.Module):  # type: ignore[name-defined]
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )

        def forward(self, batch: Any) -> Any:
            return self.net(batch)

    class _Net(nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = _Block(in_channels, width)
            self.pool = nn.MaxPool2d(kernel_size=2)
            self.enc2 = _Block(width, width * 2)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec = _Block(width * 3, width)
            self.head = nn.Conv2d(width, 1, kernel_size=1)

        def forward(self, batch: Any) -> Any:
            skip = self.enc1(batch)
            deep = self.enc2(self.pool(skip))
            lifted = self.up(deep)
            if lifted.shape[-2:] != skip.shape[-2:]:
                lifted = nn.functional.interpolate(lifted, size=skip.shape[-2:], mode="nearest")
            merged = torch.cat((skip, lifted), dim=1)
            return self.head(self.dec(merged))

    return _Net()


def _build_timm(model_name: str, in_channels: int, pretrained: bool, encoder_seed: int) -> Any:
    timm = _require_timm()
    torch = _require_torch()
    if not pretrained:
        torch.manual_seed(encoder_seed)

    class _Map(torch.nn.Module):  # type: ignore[name-defined]
        def __init__(self, trunk: Any) -> None:
            super().__init__()
            self.trunk = trunk

        def forward(self, batch: Any) -> Any:
            features = self.trunk(batch)
            if isinstance(features, (list, tuple)):
                return features[-1]
            return features

    trunk = timm.create_model(
        model_name,
        pretrained=pretrained,
        features_only=True,
        out_indices=(-1,),
        in_chans=in_channels,
    )
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    wrapped = _Map(trunk)
    wrapped.eval()
    return wrapped

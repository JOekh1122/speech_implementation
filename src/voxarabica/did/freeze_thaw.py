"""Two-stage Freeze-and-Thaw DID training schedule and dynamic batch sizing."""

from __future__ import annotations

from enum import Enum
import math
from typing import Iterable, Protocol, Sequence


class _HasRequiresGrad(Protocol):
    requires_grad: bool


class HasParameters(Protocol):
    """Duck-typed PyTorch module protocol exposing trainable parameters."""

    def parameters(self) -> Iterable[_HasRequiresGrad]:
        ...


class TrainingStage(str, Enum):
    """Current phase of VoxArabica's Freeze-and-Thaw DID training loop."""

    FROZEN = "frozen"
    THAWED = "thawed"


def _set_grad(modules: Sequence[HasParameters], requires_grad: bool) -> None:
    for module in modules:
        for param in module.parameters():
            param.requires_grad = requires_grad


def compute_dynamic_batch_size(
    duration_sec: float,
    target_batch_sec: float = 75.0,
    multiple_of: int = 4,
) -> int:
    """Compute a GPU-aligned batch size targeting ~target_batch_sec of audio per step."""
    if duration_sec <= 0 or target_batch_sec <= 0 or multiple_of <= 0:
        raise ValueError("duration_sec, target_batch_sec, and multiple_of must be positive")
    raw = math.floor(target_batch_sec / duration_sec)
    aligned = (raw // multiple_of) * multiple_of
    return max(multiple_of, aligned)


def apply_freeze_stage(
    encoder_layers: Sequence[HasParameters],
    head_modules: Sequence[HasParameters],
    *,
    feature_modules: Sequence[HasParameters] = (),
) -> None:
    """Lock pre-trained encoder layers while allowing the classification head to train."""
    _set_grad(feature_modules, False)
    _set_grad(encoder_layers, False)
    _set_grad(head_modules, True)


def apply_thaw_stage(
    encoder_layers: Sequence[HasParameters],
    head_modules: Sequence[HasParameters],
    *,
    thaw_depth: int,
    feature_modules: Sequence[HasParameters] = (),
) -> None:
    """Keep layers [0..thaw_depth-1] frozen and unfreeze [thaw_depth..N-1] + head."""
    if not 0 <= thaw_depth < len(encoder_layers):
        raise ValueError(
            f"thaw_depth={thaw_depth} out of range for {len(encoder_layers)} encoder layers"
        )
    _set_grad(feature_modules, False)
    _set_grad(encoder_layers[:thaw_depth], False)
    _set_grad(encoder_layers[thaw_depth:], True)
    _set_grad(head_modules, True)


class FreezeThawController:
    """Manages automatic transition from Stage 1 (FROZEN) to Stage 2 (THAWED)."""

    def __init__(
        self,
        encoder_layers: Sequence[HasParameters],
        head_modules: Sequence[HasParameters],
        *,
        freeze_steps: int = 192,
        thaw_depth: int = 2,
        feature_modules: Sequence[HasParameters] = (),
    ) -> None:
        if freeze_steps < 0:
            raise ValueError("freeze_steps must be non-negative")
        if not 0 <= thaw_depth < len(encoder_layers):
            raise ValueError(
                f"thaw_depth={thaw_depth} out of range for {len(encoder_layers)} encoder layers"
            )
        self._encoder_layers = list(encoder_layers)
        self._head_modules = list(head_modules)
        self._feature_modules = list(feature_modules)
        self.freeze_steps = freeze_steps
        self.thaw_depth = thaw_depth
        self.stage = TrainingStage.FROZEN
        apply_freeze_stage(
            self._encoder_layers,
            self._head_modules,
            feature_modules=self._feature_modules,
        )

    def on_step_begin(self, step: int) -> TrainingStage:
        """Update parameter trainability if step crosses freeze_steps and return stage."""
        if self.stage is TrainingStage.FROZEN and step >= self.freeze_steps:
            apply_thaw_stage(
                self._encoder_layers,
                self._head_modules,
                thaw_depth=self.thaw_depth,
                feature_modules=self._feature_modules,
            )
            self.stage = TrainingStage.THAWED
        return self.stage

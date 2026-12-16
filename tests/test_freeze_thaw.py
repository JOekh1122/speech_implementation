"""Tests for Freeze-and-Thaw DID training mechanics (Seam 4)."""

import pytest

from voxarabica.did.freeze_thaw import (
    FreezeThawController,
    TrainingStage,
    apply_freeze_stage,
    apply_thaw_stage,
    compute_dynamic_batch_size,
)


class FakeParam:
    def __init__(self, requires_grad: bool = True) -> None:
        self.requires_grad = requires_grad


class FakeModule:
    def __init__(self, n_params: int = 2) -> None:
        self._params = [FakeParam() for _ in range(n_params)]

    def parameters(self) -> list[FakeParam]:
        return self._params


def _make_fake_model(num_layers: int = 12):
    feature_modules = [FakeModule(2)]
    encoder_layers = [FakeModule(2) for _ in range(num_layers)]
    head_modules = [FakeModule(2)]
    return feature_modules, encoder_layers, head_modules


def _all_grad(mod: FakeModule) -> list[bool]:
    return [p.requires_grad for p in mod.parameters()]


def test_freeze_stage_locks_encoder_and_feature_modules_while_keeping_head_trainable():
    feature_mods, layers, head_mods = _make_fake_model(12)

    apply_freeze_stage(layers, head_mods, feature_modules=feature_mods)

    assert all(not g for m in feature_mods for g in _all_grad(m))
    assert all(not g for layer in layers for g in _all_grad(layer))
    assert all(g for m in head_mods for g in _all_grad(m))


def test_thaw_stage_keeps_bottom_layers_frozen_and_unfreezes_from_thaw_depth():
    feature_mods, layers, head_mods = _make_fake_model(12)
    apply_freeze_stage(layers, head_mods, feature_modules=feature_mods)

    apply_thaw_stage(layers, head_mods, thaw_depth=2, feature_modules=feature_mods)

    assert all(not g for m in feature_mods for g in _all_grad(m))
    assert all(not g for layer in layers[:2] for g in _all_grad(layer))
    assert all(g for layer in layers[2:] for g in _all_grad(layer))
    assert all(g for m in head_mods for g in _all_grad(m))


def test_controller_transitions_from_frozen_to_thawed_at_exact_freeze_steps():
    feature_mods, layers, head_mods = _make_fake_model(12)
    controller = FreezeThawController(
        layers,
        head_mods,
        freeze_steps=192,
        thaw_depth=2,
        feature_modules=feature_mods,
    )

    assert controller.stage is TrainingStage.FROZEN
    assert controller.on_step_begin(0) is TrainingStage.FROZEN
    assert all(not g for g in _all_grad(layers[5]))

    assert controller.on_step_begin(191) is TrainingStage.FROZEN
    assert all(not g for g in _all_grad(layers[5]))

    assert controller.on_step_begin(192) is TrainingStage.THAWED
    assert all(not g for g in _all_grad(layers[1]))
    assert all(g for g in _all_grad(layers[2]))
    assert all(g for g in _all_grad(layers[11]))


@pytest.mark.parametrize("bad_depth", [-1, 12, 24])
def test_invalid_thaw_depth_raises_value_error(bad_depth: int):
    feature_mods, layers, head_mods = _make_fake_model(12)
    with pytest.raises(ValueError):
        apply_thaw_stage(layers, head_mods, thaw_depth=bad_depth, feature_modules=feature_mods)


def test_dynamic_batch_size_targets_75s_audio_and_aligns_to_multiple():
    assert compute_dynamic_batch_size(4.6875, target_batch_sec=75.0, multiple_of=4) == 16
    assert compute_dynamic_batch_size(10.0, target_batch_sec=75.0, multiple_of=4) == 4
    assert compute_dynamic_batch_size(30.0, target_batch_sec=75.0, multiple_of=4) == 4
    with pytest.raises(ValueError):
        compute_dynamic_batch_size(0.0)

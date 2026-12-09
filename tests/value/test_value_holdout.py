#!/usr/bin/env python

import numpy as np
import pytest
import torch

from lerobot.configs.value_train import ValueValidationConfig
from lerobot.scripts.lerobot_value_train import (
    best_validation_entry,
    evaluate_value_model,
    load_validation_history,
    save_validation_history,
)
from lerobot.values.holdout import (
    frame_positions_for_episodes,
    split_episodes,
    subsample_evenly,
    summarize_value_errors,
)


def test_split_episodes_disabled_keeps_everything():
    train, val = split_episodes([0, 0, 1, 2, 2])
    assert train.tolist() == [0, 1, 2]
    assert val.size == 0


def test_split_episodes_ratio_is_disjoint_and_deterministic():
    frame_episode_ids = np.repeat(np.arange(20), 7)
    train_a, val_a = split_episodes(frame_episode_ids, val_ratio=0.2, seed=3)
    train_b, val_b = split_episodes(frame_episode_ids, val_ratio=0.2, seed=3)
    _, val_c = split_episodes(frame_episode_ids, val_ratio=0.2, seed=4)

    assert val_a.size == 4
    assert np.intersect1d(train_a, val_a).size == 0
    assert np.union1d(train_a, val_a).tolist() == list(range(20))
    assert np.array_equal(val_a, val_b) and np.array_equal(train_a, train_b)
    assert not np.array_equal(val_a, val_c)


def test_split_episodes_small_ratio_holds_out_at_least_one():
    _, val = split_episodes(np.arange(5), val_ratio=0.01)
    assert val.size == 1


def test_split_episodes_explicit_list_takes_precedence():
    train, val = split_episodes(np.arange(6), val_ratio=0.5, val_episodes=[4, 1, 4])
    assert val.tolist() == [1, 4]
    assert train.tolist() == [0, 2, 3, 5]


def test_split_episodes_rejects_bad_requests():
    with pytest.raises(ValueError):
        split_episodes(np.arange(4), val_episodes=[9])
    with pytest.raises(ValueError):
        split_episodes(np.arange(4), val_episodes=[0, 1, 2, 3])
    with pytest.raises(ValueError):
        split_episodes(np.arange(4), val_ratio=1.0)
    with pytest.raises(ValueError):
        split_episodes([])


def test_frame_positions_for_episodes_never_mixes_episodes():
    frame_episode_ids = np.array([0, 0, 1, 1, 1, 2, 3, 3])
    positions = frame_positions_for_episodes(frame_episode_ids, [1, 3])
    assert positions.tolist() == [2, 3, 4, 6, 7]


def test_subsample_evenly_is_fixed_and_bounded():
    positions = np.arange(100, 200)
    assert np.array_equal(subsample_evenly(positions, None), positions)
    assert np.array_equal(subsample_evenly(positions, 500), positions)

    kept = subsample_evenly(positions, 10)
    assert kept.size == 10
    assert kept[0] == 100 and kept[-1] == 199
    assert np.all(np.diff(kept) > 0)
    assert np.array_equal(kept, subsample_evenly(positions, 10))


def test_summarize_value_errors_frame_and_episode_means():
    predictions = np.array([-0.5, -0.5, -0.5, -0.5, 0.0])
    targets = np.array([-0.4, -0.6, -0.5, -0.5, -1.0])
    episode_ids = np.array([0, 0, 0, 0, 1])

    summary = summarize_value_errors(predictions, targets, episode_ids)
    assert summary["num_frames"] == 5
    assert summary["num_episodes"] == 2
    assert summary["value_mae"] == pytest.approx((0.1 + 0.1 + 0.0 + 0.0 + 1.0) / 5)
    # Episode 0 has mean error 0.05, episode 1 has 1.0: the short failing episode weighs as much.
    assert summary["value_mae_episode"] == pytest.approx((0.05 + 1.0) / 2)
    assert summary["value_bias"] == pytest.approx((-0.1 + 0.1 + 0.0 + 0.0 + 1.0) / 5)


def test_summarize_value_errors_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        summarize_value_errors([0.0, 0.0], [0.0], [0, 0])
    with pytest.raises(ValueError):
        summarize_value_errors([], [], [])


def test_validation_config_is_disabled_by_default():
    cfg = ValueValidationConfig()
    cfg.validate()
    assert not cfg.enabled
    assert ValueValidationConfig(ratio=0.1).enabled
    assert ValueValidationConfig(episodes=[3]).enabled


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio": 1.0},
        {"ratio": -0.1},
        {"episodes": [-1]},
        {"ratio": 0.1, "freq": 0},
        {"max_frames": 0},
        {"metric": "loss"},
    ],
)
def test_validation_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ValueValidationConfig(**kwargs).validate()


class _FakeValueModel(torch.nn.Module):
    """Predicts `x` itself, so the error is fully determined by the targets written by the hook."""

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(()))
        self.modes_seen: list[bool] = []

    def predict_value(self, batch):
        self.modes_seen.append(self.training)
        return batch["x"] + self.offset


class _FakeFrames(torch.utils.data.Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        return {"x": torch.tensor(self.values[idx], dtype=torch.float32), "index": idx}


def test_evaluate_value_model_scores_only_requested_frames_and_restores_mode():
    dataset = _FakeFrames([0.0, -0.1, -0.2, -0.3, -0.4, -0.5])
    target_lookup = torch.tensor([0.0, -0.1, -0.2, -0.5, -0.4, -0.9])

    def hook(batch, step):
        batch["observation.value_target"] = target_lookup[batch["index"]]
        return batch

    model = _FakeValueModel()
    model.train()
    summary = evaluate_value_model(
        value_model=model,
        dataset=dataset,
        positions=np.array([3, 4, 5]),
        episode_ids=np.array([1, 1, 2]),
        preprocessor=lambda batch: batch,
        target_key="observation.value_target",
        batch_size=2,
        raw_batch_hook=hook,
    )

    assert summary["num_frames"] == 3
    assert summary["num_episodes"] == 2
    assert summary["value_mae"] == pytest.approx((0.2 + 0.0 + 0.4) / 3, abs=1e-6)
    assert summary["value_mae_episode"] == pytest.approx((0.1 + 0.4) / 2, abs=1e-6)
    assert model.modes_seen and not any(model.modes_seen)
    assert model.training


def test_evaluate_value_model_requires_targets():
    with pytest.raises(KeyError):
        evaluate_value_model(
            value_model=_FakeValueModel(),
            dataset=_FakeFrames([0.0, 0.0]),
            positions=np.array([0, 1]),
            episode_ids=np.array([0, 0]),
            preprocessor=lambda batch: batch,
            target_key="observation.value_target",
            batch_size=2,
        )


def test_best_validation_entry_picks_lowest_and_earliest():
    history = [
        {"step": 500, "val_value_mae": 0.20},
        {"step": 1000, "val_value_mae": 0.09},
        {"step": 1500, "val_value_mae": 0.09},
        {"step": 2000, "val_value_mae": 0.11},
    ]
    assert best_validation_entry(history, "val_value_mae")["step"] == 1000
    assert best_validation_entry([], "val_value_mae") is None
    assert best_validation_entry(history, "val_value_mae_episode") is None


def test_validation_history_roundtrip(tmp_path):
    assert load_validation_history(tmp_path) == []
    history = [{"step": 500, "val_value_mae": 0.2, "value_mae_gap": 0.05}]
    save_validation_history(tmp_path / "run", history)
    assert load_validation_history(tmp_path / "run") == history

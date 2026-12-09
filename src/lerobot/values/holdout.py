#!/usr/bin/env python

"""Episode-level hold-out helpers for value-function training.

A value model can drive its training loss arbitrarily low by memorising the episodes it is trained on.
The only way to see this is to score episodes the optimiser never touched. The helpers in this module
split a dataset **by episode** (never by frame: neighbouring frames of one episode are near-duplicates),
pick a fixed set of frames to probe, and aggregate the per-frame errors.

Everything here is plain NumPy so that it can be unit-tested without building a model.
"""

from collections.abc import Sequence

import numpy as np


def split_episodes(
    episode_ids: Sequence[int] | np.ndarray,
    val_ratio: float = 0.0,
    val_episodes: Sequence[int] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split episode ids into (train, validation).

    Args:
        episode_ids: Episode index of every frame, or the unique episode ids. Duplicates are ignored.
        val_ratio: Fraction of episodes to hold out. Ignored when `val_episodes` is given.
        val_episodes: Explicit episode ids to hold out.
        seed: Seed of the random split. The split depends only on the set of episode ids and this seed,
            so it stays identical across runs, resumes and different training seeds.

    Returns:
        Two sorted, disjoint int64 arrays. The validation array is empty when validation is disabled.
    """
    unique_ids = np.unique(np.asarray(episode_ids, dtype=np.int64))
    if unique_ids.size == 0:
        raise ValueError("Cannot split an empty set of episodes.")

    if val_episodes is not None and len(val_episodes) > 0:
        val_ids = np.unique(np.asarray(val_episodes, dtype=np.int64))
        missing = np.setdiff1d(val_ids, unique_ids)
        if missing.size > 0:
            raise ValueError(f"Validation episodes not found in the dataset: {missing.tolist()}")
    elif val_ratio > 0:
        if not val_ratio < 1:
            raise ValueError(f"'val_ratio' must be in [0, 1), got {val_ratio}.")
        num_val = max(1, int(round(unique_ids.size * val_ratio)))
        rng = np.random.default_rng(seed)
        val_ids = np.sort(rng.permutation(unique_ids)[:num_val])
    else:
        return unique_ids, np.empty(0, dtype=np.int64)

    train_ids = np.setdiff1d(unique_ids, val_ids)
    if train_ids.size == 0:
        raise ValueError("The validation split holds out every episode; nothing is left to train on.")
    return train_ids, val_ids


def frame_positions_for_episodes(
    frame_episode_ids: Sequence[int] | np.ndarray,
    episodes: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return the dataset positions (0..num_frames-1) of all frames belonging to `episodes`."""
    frame_episode_ids = np.asarray(frame_episode_ids, dtype=np.int64)
    mask = np.isin(frame_episode_ids, np.asarray(episodes, dtype=np.int64))
    return np.flatnonzero(mask).astype(np.int64)


def subsample_evenly(positions: Sequence[int] | np.ndarray, max_frames: int | None) -> np.ndarray:
    """Keep at most `max_frames` positions, evenly spaced, so the probe set is fixed across evaluations."""
    positions = np.asarray(positions, dtype=np.int64)
    if max_frames is None or max_frames <= 0 or positions.size <= max_frames:
        return positions
    keep = np.linspace(0, positions.size - 1, num=max_frames).round().astype(np.int64)
    return positions[np.unique(keep)]


def summarize_value_errors(
    predictions: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    episode_ids: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Aggregate per-frame value errors.

    Returns:
        `value_mae`: mean absolute error over frames.
        `value_mae_episode`: mean over episodes of the per-episode mean absolute error, so that long
            episodes do not dominate.
        `value_bias`: mean signed error (prediction - target).
        `num_frames` / `num_episodes`: size of the probe set.
    """
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    episode_ids = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    if not (predictions.size == targets.size == episode_ids.size):
        raise ValueError(
            "predictions, targets and episode_ids must have the same length, got "
            f"{predictions.size}, {targets.size} and {episode_ids.size}."
        )
    if predictions.size == 0:
        raise ValueError("Cannot summarize an empty set of predictions.")

    signed = predictions - targets
    abs_error = np.abs(signed)
    unique_ids, inverse = np.unique(episode_ids, return_inverse=True)
    per_episode = np.bincount(inverse, weights=abs_error) / np.bincount(inverse)
    return {
        "value_mae": float(abs_error.mean()),
        "value_mae_episode": float(per_episode.mean()),
        "value_bias": float(signed.mean()),
        "num_frames": int(predictions.size),
        "num_episodes": int(unique_ids.size),
    }

#!/usr/bin/env python

import json
import logging
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from termcolor import colored
from torch.optim import Optimizer

from lerobot.configs import parser
from lerobot.configs.value_train import ValueTrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.rl.wandb_utils import make_logger
from lerobot.utils.constants import CHECKPOINTS_DIR
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import format_big_number, has_method, init_logging
from lerobot.values.holdout import (
    frame_positions_for_episodes,
    split_episodes,
    subsample_evenly,
    summarize_value_errors,
)

BEST_CHECKPOINT_DIR = "best"
VALIDATION_HISTORY_NAME = "validation_history.json"


@torch.no_grad()
def evaluate_value_model(
    value_model: PreTrainedPolicy,
    dataset: torch.utils.data.Dataset,
    positions: np.ndarray,
    episode_ids: np.ndarray,
    preprocessor: Callable[[Any], Any],
    target_key: str,
    batch_size: int,
    num_workers: int = 0,
    raw_batch_hook: Callable[[Any, int], Any] | None = None,
    autocast: Callable[[], Any] = nullcontext,
) -> dict[str, float]:
    """Score a fixed set of frames and return the value-error summary.

    The model is put in eval mode for the duration of the call and restored afterwards. `positions` are
    dataset positions and `episode_ids` the episode index of each of them, in the same order.
    """
    if len(positions) != len(episode_ids):
        raise ValueError("'positions' and 'episode_ids' must have the same length.")

    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, [int(i) for i in positions]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    was_training = value_model.training
    value_model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    try:
        for batch in loader:
            if raw_batch_hook is not None:
                batch = raw_batch_hook(batch, 0)
            if target_key not in batch:
                raise KeyError(f"Missing target key '{target_key}' in the validation batch.")
            targets.append(torch.as_tensor(batch[target_key]).detach().float().cpu().numpy().reshape(-1))
            batch = preprocessor(batch)
            with autocast():
                pred = value_model.predict_value(batch)
            predictions.append(pred.detach().float().cpu().numpy().reshape(-1))
    finally:
        value_model.train(was_training)

    return summarize_value_errors(np.concatenate(predictions), np.concatenate(targets), episode_ids)


def load_validation_history(output_dir: Path) -> list[dict[str, Any]]:
    history_path = Path(output_dir) / VALIDATION_HISTORY_NAME
    if not history_path.is_file():
        return []
    with open(history_path) as f:
        return json.load(f)


def save_validation_history(output_dir: Path, history: list[dict[str, Any]]) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(output_dir) / VALIDATION_HISTORY_NAME, "w") as f:
        json.dump(history, f, indent=2)


def best_validation_entry(history: list[dict[str, Any]], metric_key: str) -> dict[str, Any] | None:
    """Return the entry with the lowest `metric_key` (earliest step wins ties), or None."""
    scored = [entry for entry in history if metric_key in entry]
    if not scored:
        return None
    return min(scored, key=lambda entry: (entry[metric_key], entry["step"]))


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    lr_scheduler=None,
    lock=None,
) -> tuple[MetricsTracker, dict]:
    start_time = time.perf_counter()
    policy.train()

    with accelerator.autocast():
        loss, output_dict = policy.forward(batch)

    accelerator.backward(loss)

    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float("inf"), error_if_nonfinite=False
        )

    with lock if lock is not None else nullcontext():
        optimizer.step()

    optimizer.zero_grad()

    if lr_scheduler is not None:
        lr_scheduler.step()

    if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    train_metrics.loss = loss.item()
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def value_train(
    cfg: ValueTrainPipelineConfig,
    accelerator: Accelerator | None = None,
):
    cfg.validate()

    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        force_cpu = cfg.value.device == "cpu"
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[ddp_kwargs],
            cpu=force_cpu,
        )

    init_logging(accelerator=accelerator)
    is_main_process = accelerator.is_main_process

    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    wandb_logger = make_logger(cfg) if is_main_process else None
    if wandb_logger is None and is_main_process:
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    device = accelerator.device
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if is_main_process:
        logging.info("Creating dataset")
        dataset = make_dataset(cfg)

    accelerator.wait_for_everyone()

    if not is_main_process:
        dataset = make_dataset(cfg)

    if is_main_process:
        logging.info("Creating value model")
    value_model = make_policy(
        cfg=cfg.value,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )

    value_target_raw_batch_hook = None
    if has_method(value_model, "build_training_raw_batch_hook"):
        value_target_raw_batch_hook = value_model.build_training_raw_batch_hook(
            dataset=dataset,
            targets_cfg=cfg.targets,
            reward_cfg=cfg.reward,
        )
        cfg.reward = value_model.config.reward
        if is_main_process:
            logging.info("Using value model raw-batch hook for target construction.")
    elif is_main_process:
        logging.info("Value model does not define a raw-batch hook; using dataset targets as-is.")

    # Optional episode-level hold-out. The split is by episode: held-out episodes are never sampled for
    # training and are scored periodically to expose memorisation of the training episodes.
    train_dataset = dataset
    num_train_frames = dataset.num_frames
    num_train_episodes = dataset.num_episodes
    val_positions = val_episode_ids = None
    probe_positions = probe_episode_ids = None
    if cfg.validation.enabled:
        frame_episode_ids = np.asarray(dataset.hf_dataset.with_format(None)["episode_index"], dtype=np.int64)
        train_episodes, val_episodes = split_episodes(
            frame_episode_ids,
            val_ratio=cfg.validation.ratio,
            val_episodes=cfg.validation.episodes,
            seed=cfg.validation.seed,
        )
        train_positions = frame_positions_for_episodes(frame_episode_ids, train_episodes)
        val_positions = subsample_evenly(
            frame_positions_for_episodes(frame_episode_ids, val_episodes), cfg.validation.max_frames
        )
        val_episode_ids = frame_episode_ids[val_positions]
        if cfg.validation.train_probe:
            probe_positions = subsample_evenly(train_positions, len(val_positions))
            probe_episode_ids = frame_episode_ids[probe_positions]
        train_dataset = torch.utils.data.Subset(dataset, train_positions.tolist())
        num_train_frames = len(train_positions)
        num_train_episodes = len(train_episodes)
        if is_main_process:
            logging.info(
                f"Holding out {len(val_episodes)} episodes for validation: {val_episodes.tolist()} "
                f"({len(val_positions)} frames scored every {cfg.validation.freq} steps)"
            )

    accelerator.wait_for_everyone()

    processor_kwargs = {}
    postprocessor_kwargs = {}
    if (cfg.value.pretrained_path and not cfg.resume) or not cfg.value.pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    if cfg.value.pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**(cfg.value.input_features or {}), **(cfg.value.output_features or {})},
                "norm_map": cfg.value.normalization_mapping,
            },
        }
        processor_kwargs["preprocessor_overrides"]["rename_observations_processor"] = {
            "rename_map": cfg.rename_map
        }
        postprocessor_kwargs["postprocessor_overrides"] = {
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": cfg.value.output_features or {},
                "norm_map": cfg.value.normalization_mapping,
            },
        }
        if cfg.value.mode == "vision_only":
            processor_kwargs["preprocessor_overrides"].pop("normalizer_processor", None)
            postprocessor_kwargs["postprocessor_overrides"].pop("unnormalizer_processor", None)

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.value,
        pretrained_path=cfg.value.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, value_model)

    step = 0
    if cfg.resume:
        if cfg.checkpoint_path is None:
            raise ValueError("'checkpoint_path' is missing while resume=true.")
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)

    num_learnable_params = sum(p.numel() for p in value_model.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in value_model.parameters())

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        if cfg.validation.enabled:
            logging.info(f"{num_train_frames=} ({format_big_number(num_train_frames)})")
            logging.info(f"{num_train_episodes=}")
        num_processes = accelerator.num_processes
        effective_bs = cfg.batch_size * num_processes
        logging.info(f"Effective batch size: {cfg.batch_size} x {num_processes} = {effective_bs}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    dataloader = torch.utils.data.DataLoader(
        train_dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=not cfg.dataset.streaming,
        sampler=None,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    accelerator.wait_for_everyone()
    value_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        value_model, optimizer, dataloader, lr_scheduler
    )
    dl_iter = cycle(dataloader)

    value_model.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    effective_batch_size = cfg.batch_size * accelerator.num_processes
    train_tracker = MetricsTracker(
        effective_batch_size,
        num_train_frames,
        num_train_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    if is_main_process:
        logging.info(
            f"Start value training on a fixed dataset, with effective batch size: {effective_batch_size}"
        )

    logged_first_prompt = False

    validation_metric_key = f"val_{cfg.validation.metric}"
    validation_history: list[dict[str, Any]] = []
    if cfg.validation.enabled and cfg.resume and is_main_process:
        validation_history = [e for e in load_validation_history(cfg.output_dir) if e["step"] <= step]

    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if value_target_raw_batch_hook is not None:
            batch = value_target_raw_batch_hook(batch, step)
        batch = preprocessor(batch)

        if is_main_process and not logged_first_prompt and cfg.value.task_field in batch:
            task_batch = batch[cfg.value.task_field]
            if isinstance(task_batch, str):
                first_prompt = task_batch
            elif len(task_batch) > 0:
                first_prompt = task_batch[0]
            else:
                first_prompt = None
            if first_prompt is not None:
                logging.info("First value prompt:\n%s", first_prompt)
                logged_first_prompt = True

        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker, output_dict = update_policy(
            train_tracker,
            value_model,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
        )

        step += 1
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps

        if is_log_step:
            logging.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        is_validation_step = cfg.validation.enabled and (step % cfg.validation.freq == 0 or step == cfg.steps)
        if is_validation_step:
            if is_main_process:
                unwrapped_value = accelerator.unwrap_model(value_model)
                eval_kwargs = {
                    "value_model": unwrapped_value,
                    "dataset": dataset,
                    "preprocessor": preprocessor,
                    "target_key": cfg.targets.target_field,
                    "batch_size": cfg.batch_size,
                    "num_workers": cfg.num_workers,
                    "raw_batch_hook": value_target_raw_batch_hook,
                    "autocast": accelerator.autocast,
                }
                val_summary = evaluate_value_model(
                    positions=val_positions, episode_ids=val_episode_ids, **eval_kwargs
                )
                entry: dict[str, Any] = {"step": step}
                entry.update({f"val_{k}": v for k, v in val_summary.items()})
                if probe_positions is not None:
                    probe_summary = evaluate_value_model(
                        positions=probe_positions, episode_ids=probe_episode_ids, **eval_kwargs
                    )
                    entry.update({f"train_probe_{k}": v for k, v in probe_summary.items()})
                    # Positive and growing gap = the model is memorising the training episodes.
                    entry["value_mae_gap"] = val_summary["value_mae"] - probe_summary["value_mae"]

                previous_best = best_validation_entry(validation_history, validation_metric_key)
                validation_history.append(entry)
                save_validation_history(cfg.output_dir, validation_history)
                is_best = previous_best is None or (
                    entry[validation_metric_key] < previous_best[validation_metric_key]
                )
                logging.info(
                    f"Validation at step {step}: "
                    + " ".join(f"{k}={v:.4f}" for k, v in entry.items() if isinstance(v, float))
                    + (" (best so far)" if is_best else "")
                )
                if wandb_logger:
                    wandb_logger.log_dict({k: v for k, v in entry.items() if k != "step"}, step, mode="eval")

                if cfg.validation.save_best and cfg.save_checkpoint and is_best:
                    best_dir = Path(cfg.output_dir) / CHECKPOINTS_DIR / BEST_CHECKPOINT_DIR
                    save_checkpoint(
                        checkpoint_dir=best_dir,
                        step=step,
                        cfg=cfg,
                        policy=unwrapped_value,
                        optimizer=optimizer,
                        scheduler=lr_scheduler,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                    )
                    logging.info(f"Saved best value checkpoint (step {step}) to {best_dir}")

            accelerator.wait_for_everyone()

        if cfg.save_checkpoint and is_saving_step:
            if is_main_process:
                logging.info(f"Checkpoint value model after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(value_model),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("End of value training")

        if cfg.value.push_to_hub:
            unwrapped_value = accelerator.unwrap_model(value_model)
            if cfg.value.use_peft:
                unwrapped_value.push_model_to_hub(cfg, peft_model=unwrapped_value)
            else:
                unwrapped_value.push_model_to_hub(cfg)
            preprocessor.push_to_hub(cfg.value.repo_id)

    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    register_third_party_plugins()
    value_train()


if __name__ == "__main__":
    main()

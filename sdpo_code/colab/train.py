"""C-006 SDPO objective and training loop (notebook cell 15).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import dataclasses
import functools
import hashlib
import json
import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import (
    append_jsonl, atomic_write_json, atomic_write_text, derive_seed, read_json, read_jsonl, ResolvedConfig,
    TrainingConfig,
)
from .model import adapter_context, backbone_hidden, LoadedModel, model_core


def completion_logprob(model: Any, x_t: Any, x0: Any, masked: Any, prompt_len: int, pad_id: int | None) -> Any:
    """Sum over masked completion positions of log p(x0_j | x_t) under shifted logits. Returns one value per row."""
    import torch

    attention_mask = (x_t != pad_id).long() if pad_id is not None else None
    _backbone, head = model_core(model)
    hidden = backbone_hidden(model, x_t, attention_mask)
    length = masked.shape[1]
    predictors = hidden[:, prompt_len - 1 : prompt_len - 1 + length][masked]
    logits = head(predictors).float()
    targets = x0[:, prompt_len:][masked]
    token_logprob = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    rows = torch.arange(x0.shape[0], device=x0.device).unsqueeze(1).expand_as(masked)[masked]
    return torch.zeros(x0.shape[0], dtype=token_logprob.dtype, device=x0.device).index_add(0, rows, token_logprob)


def sample_group_masks(n: int, length: int, t_min: float, generator: Any) -> tuple[float, Any]:
    """One t per group, independent Bernoulli(t) masks per completion, at least one masked token per row."""
    import torch

    t = t_min + (1.0 - t_min) * float(torch.rand((), generator=generator))
    masked = torch.rand((n, length), generator=generator) < t
    for row in torch.nonzero(~masked.any(dim=1)).flatten().tolist():
        masked[row, int(torch.randint(length, (1,), generator=generator))] = True
    return t, masked


def sdpo_group_loss(model: Any, group: Mapping[str, Any], *, beta: float, reward_scale: float, t_min: float,
                    mask_id: int, pad_id: int | None, generator: Any, device: str) -> tuple[Any, dict[str, float]]:
    import torch

    prompt = torch.tensor(group["prompt_ids"], dtype=torch.long, device=device)
    completions = torch.tensor(group["completion_ids"], dtype=torch.long, device=device)
    rewards = torch.tensor(group["rewards"], dtype=torch.float32, device=device)
    n, length = completions.shape
    prompt_len = prompt.numel()
    x0 = torch.cat([prompt.unsqueeze(0).expand(n, -1), completions], dim=1)
    t, masked_cpu = sample_group_masks(n, length, t_min, generator)
    masked = masked_cpu.to(device)
    x_t = x0.clone()
    region = x_t[:, prompt_len:]
    region[masked] = mask_id
    policy_lp = completion_logprob(model, x_t, x0, masked, prompt_len, pad_id)
    with torch.no_grad(), adapter_context(model, False):
        reference_lp = completion_logprob(model, x_t, x0, masked, prompt_len, pad_id)
    log_ratio = policy_lp - reference_lp
    implicit = beta * log_ratio / t
    target = torch.softmax(reward_scale * rewards, dim=0)
    log_pred = torch.log_softmax(implicit, dim=0)
    loss = torch.sum(torch.special.xlogy(target, target) - target * log_pred)
    best, worst = int(rewards.argmax()), int(rewards.argmin())
    has_preference = bool(rewards[best] > rewards[worst])
    stats = {
        "loss": float(loss.detach()),
        "cross_entropy": float(-(target * log_pred).sum().detach()),
        "t": t,
        "masked_fraction": float(masked.float().mean()),
        "masked_tokens": float(masked.sum()),
        "implicit_margin": float((implicit[best] - implicit[worst]).detach()) if has_preference else float("nan"),
        "rank_correct": float(implicit[best] > implicit[worst]) if has_preference else float("nan"),
        "log_ratio_mean": float(log_ratio.detach().mean()),
        "reward_spread": float(rewards[best] - rewards[worst]),
    }
    return loss, stats


def build_training_groups(rollout_rows: Sequence[Mapping[str, Any]], training: TrainingConfig) -> tuple[list[dict], dict[str, int]]:
    groups, counts = [], Counter()
    for row in rollout_rows:
        if row.get("skipped"):
            counts["skipped_prompt"] += 1
            continue
        rewards = [float(value) for value in row["rewards"]]
        if training.skip_uniform_groups and max(rewards) == min(rewards):
            counts["uniform_reward"] += 1
            continue
        groups.append({"task_id": row["task_id"], "prompt_ids": row["prompt_ids"], "completion_ids": row["completion_ids"],
                       "rewards": rewards})
        counts["used"] += 1
    return groups, dict(counts)


def training_group_order(n_groups: int, epochs: int, seed: int) -> list[int]:
    order: list[int] = []
    for epoch in range(epochs):
        permutation = list(range(n_groups))
        random.Random(derive_seed(seed, "train-order", epoch)).shuffle(permutation)
        order.extend(permutation)
    return order


def lr_multiplier(step: int, *, warmup: int, total: int, min_ratio: float) -> float:
    """LambdaLR factor for scheduler step `step` (0-based): linear warmup, then cosine to min_ratio."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def training_fingerprint(config: ResolvedConfig, groups: Sequence[Mapping[str, Any]]) -> str:
    payload = {
        "training": dataclasses.asdict(config.settings.training),
        "seed": config.seed,
        "model": dataclasses.asdict(config.settings.model),
        "groups": hashlib.sha256(json.dumps([[g["task_id"], g["rewards"]] for g in groups]).encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _finite_or_none(value: float) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _nanmean(values: Sequence[float]) -> float | None:
    finite = [value for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return float(sum(finite) / len(finite)) if finite else None


def attach_lora(lm: LoadedModel, training: TrainingConfig) -> dict[str, int]:
    from peft import LoraConfig, get_peft_model

    if hasattr(lm.model, "disable_adapter"):
        raise RuntimeError("the model already has an adapter")
    lora_config = LoraConfig(r=training.lora_r, lora_alpha=training.lora_alpha, lora_dropout=training.lora_dropout,
                             target_modules=list(training.lora_target_modules), bias="none")
    lm.model = get_peft_model(lm.model, lora_config)
    lm.model.eval()  # new LoRA modules start in training mode; sampling must not apply LoRA dropout
    trainable = sum(p.numel() for p in lm.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in lm.model.parameters())
    return {"trainable_parameters": trainable, "total_parameters": total}


def load_adapter_weights(lm: LoadedModel, adapter_dir: Path, training: TrainingConfig) -> None:
    """Load a saved adapter into the attached (fresh) adapter, after checking its shape settings match."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = read_json(Path(adapter_dir) / "adapter_config.json")
    expected = {"r": training.lora_r, "lora_alpha": training.lora_alpha,
                "target_modules": sorted(training.lora_target_modules)}
    observed = {"r": saved.get("r"), "lora_alpha": saved.get("lora_alpha"), "target_modules": sorted(saved.get("target_modules") or [])}
    if observed != expected:
        raise RuntimeError(f"adapter at {adapter_dir} was saved with {observed}, the configuration expects {expected}")
    state = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"), device="cpu")
    result = set_peft_model_state_dict(lm.model, state)
    unexpected = [key for key in getattr(result, "unexpected_keys", []) if "lora_" in key]
    if unexpected:
        raise RuntimeError(f"adapter keys did not load: {unexpected[:5]}")


def train_sdpo(lm: LoadedModel, groups: Sequence[Mapping[str, Any]], config: ResolvedConfig, *, train_dir: Path,
               echo_every: int = 10) -> dict[str, Any]:
    """Run (or resume) SDPO training. Writes train_log.jsonl, checkpoint/checkpoint.pt, adapter/, train_summary.json."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    training = config.settings.training
    model = lm.model
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or not hasattr(model, "disable_adapter"):
        raise RuntimeError("attach the LoRA adapter before training")
    if not groups:
        raise RuntimeError("no training groups: every rollout group had uniform rewards")
    order = training_group_order(len(groups), training.epochs, config.seed)
    total_steps = math.ceil(len(order) / training.groups_per_step)
    if training.max_optimizer_steps is not None:
        total_steps = min(total_steps, training.max_optimizer_steps)
    optimizer = torch.optim.AdamW(parameters, lr=training.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, functools.partial(
        lr_multiplier, warmup=training.warmup_steps, total=total_steps, min_ratio=training.min_lr_ratio))
    use_scaler = lm.dtype_name == "fp16" and lm.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda" if lm.device.startswith("cuda") else "cpu", enabled=use_scaler)
    checkpoint_path = train_dir / "checkpoint" / "checkpoint.pt"
    log_path = train_dir / "train_log.jsonl"
    fingerprint = training_fingerprint(config, groups)
    start_step = 0
    if checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["fingerprint"] != fingerprint:
            raise RuntimeError(f"{checkpoint_path} belongs to a different configuration or rollout set; change run_label "
                               "or delete the train folder to start over")
        set_peft_model_state_dict(model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"])
        kept = [row for row in read_jsonl(log_path) if row["step"] <= start_step]
        atomic_write_text(log_path, "".join(json.dumps(row) + "\n" for row in kept))
        print(f"resumed from step {start_step} of {total_steps}")
    else:
        log_path.unlink(missing_ok=True)

    def save_checkpoint(step: int) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({"step": step, "fingerprint": fingerprint, "lora": get_peft_model_state_dict(model),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict()}, temporary)
        temporary.replace(checkpoint_path)

    model.train()
    started = time.perf_counter()
    try:
        for step in range(start_step + 1, total_steps + 1):
            step_started = time.perf_counter()
            batch = order[(step - 1) * training.groups_per_step : step * training.groups_per_step]
            optimizer.zero_grad(set_to_none=True)
            collected = []
            for position, group_index in enumerate(batch):
                generator = torch.Generator().manual_seed(derive_seed(config.seed, "train-mask", step, position))
                loss, stats = sdpo_group_loss(
                    model, groups[group_index], beta=training.beta, reward_scale=training.reward_scale,
                    t_min=training.t_min, mask_id=lm.mask_id, pad_id=lm.pad_id, generator=generator, device=lm.device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step} (group {groups[group_index]['task_id']})")
                scaler.scale(loss / len(batch)).backward()
                collected.append(stats)
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, training.max_grad_norm))
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            overflow = use_scaler and scaler.get_scale() < scale_before
            learning_rate = scheduler.get_last_lr()[0]
            scheduler.step()
            row = {
                "step": step,
                "epoch": ((step - 1) * training.groups_per_step) // len(groups),
                "groups": len(batch),
                "loss": _nanmean([s["loss"] for s in collected]),
                "cross_entropy": _nanmean([s["cross_entropy"] for s in collected]),
                "implicit_margin": _nanmean([s["implicit_margin"] for s in collected]),
                "rank_accuracy": _nanmean([s["rank_correct"] for s in collected]),
                "log_ratio_mean": _nanmean([s["log_ratio_mean"] for s in collected]),
                "t_mean": _nanmean([s["t"] for s in collected]),
                "masked_fraction": _nanmean([s["masked_fraction"] for s in collected]),
                "grad_norm": _finite_or_none(grad_norm),
                "learning_rate": learning_rate,
                "overflow_skipped": bool(overflow),
                "seconds": time.perf_counter() - step_started,
            }
            append_jsonl(log_path, row)
            if step % training.checkpoint_every == 0 or step == total_steps:
                save_checkpoint(step)
            if step == start_step + 1 or step % echo_every == 0 or step == total_steps:
                print(f"step {step}/{total_steps} loss {row['loss']:.4f} margin {row['implicit_margin']} "
                      f"acc {row['rank_accuracy']} lr {learning_rate:.2e} {row['seconds']:.1f}s")
    finally:
        model.eval()
    adapter_dir = train_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    rows = read_jsonl(log_path)
    tail = rows[-20:]
    summary = {
        "steps": total_steps,
        "steps_this_session": total_steps - start_step,
        "resumed_from_step": start_step,
        "groups": len(groups),
        "epochs": training.epochs,
        "beta": training.beta,
        "reward_scale": training.reward_scale,
        "learning_rate": training.learning_rate,
        "groups_per_step": training.groups_per_step,
        "lora_r": training.lora_r,
        "lora_alpha": training.lora_alpha,
        "t_min": training.t_min,
        "dtype": lm.dtype_name,
        "loss_first": rows[0]["loss"] if rows else None,
        "loss_last": rows[-1]["loss"] if rows else None,
        "loss_mean_last_20": _nanmean([row["loss"] for row in tail]),
        "rank_accuracy_mean_last_20": _nanmean([row["rank_accuracy"] for row in tail]),
        "implicit_margin_mean_last_20": _nanmean([row["implicit_margin"] for row in tail]),
        "overflow_steps": sum(1 for row in rows if row["overflow_skipped"]),
        "seconds_this_session": time.perf_counter() - started,
        "adapter_dir": str(adapter_dir),
        "fingerprint": fingerprint,
    }
    atomic_write_json(train_dir / "train_summary.json", summary)
    return summary

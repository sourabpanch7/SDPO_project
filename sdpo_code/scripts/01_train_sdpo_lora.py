#!/usr/bin/env python
"""Stage 1: LoRA-SDPO on MBPP train pairs. Does not touch HumanEval."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root holds sdpo_code/
sys.path.insert(0, str(ROOT))

import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from sdpo_code.harness.config import MODEL_ID, run_dir
from sdpo_code.harness.model import load_model, runtime_summary
from sdpo_code.harness.preference_data import collate, load_mbpp_preferences
from sdpo_code.harness.sdpo_loss import sdpo_loss_on_batch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/content/sdpo_code_runs")
    parser.add_argument("--run-name", default="sdpo_lora_stage1")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-problems", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("=== runtime ===", flush=True)
    print(json.dumps(runtime_summary(), indent=2), flush=True)

    print("Loading model ...", flush=True)
    model, tokenizer, device = load_model(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()

    examples = load_mbpp_preferences(args.max_problems)
    print(f"Preference rows: {len(examples)}", flush=True)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
    )

    out = run_dir(args.root, args.run_name)
    losses = []
    progress = tqdm(range(1, args.steps + 1), desc="sdpo")
    for step in progress:
        batch_examples = random.sample(examples, k=min(args.batch_size, len(examples)))
        # A batch of identical rewards makes the SDPO target uniform.
        if len({example.reward for example in batch_examples}) < 2:
            batch_examples = [
                next(example for example in examples if example.reward == 1.0),
                next(example for example in examples if example.reward == 0.0),
            ]
        batch = collate(batch_examples, tokenizer, args.max_length, device)
        optimizer.zero_grad(set_to_none=True)
        loss = sdpo_loss_on_batch(
            model,
            batch["input_ids"],
            batch["prompt_lens"],
            batch["rewards"],
            mask_token_id=int(tokenizer.mask_token_id),
            beta=args.beta,
        )
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        optimizer.step()
        value = float(loss.detach())
        losses.append(value)
        progress.set_postfix(loss=f"{value:.4f}")
        if step % 50 == 0 or step == 1:
            print(f"step {step}/{args.steps} loss {value:.4f}", flush=True)

    adapter_dir = out / "lora"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    summary = {
        "steps": args.steps,
        "beta": args.beta,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "num_examples": len(examples),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean_last_20": sum(losses[-20:]) / min(20, len(losses)),
        "adapter_dir": str(adapter_dir),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()

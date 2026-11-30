"""Offline SDPO pairs from MBPP train: correct gold code vs a wrong program."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PreferenceExample:
    prompt: str
    completion: str
    reward: float
    task_id: str


def mbpp_prompt(text: str) -> str:
    return (
        "You are an expert Python programmer. Solve the following problem.\n"
        f"Problem: {text.strip()}\n"
        "Write only the Python code for the solution.\n\n"
    )


def load_mbpp_preferences(max_problems: int | None = None) -> list[PreferenceExample]:
    """Each train problem contributes a reward-1 gold solution and a reward-0 decoy.

    The decoy is another problem's solution, so rewards vary inside a batch.
    HumanEval is not used here.
    """
    from datasets import load_dataset

    try:
        dataset = load_dataset("mbpp", "sanitized", split="train")
    except Exception:
        dataset = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")

    rows = list(dataset)
    if max_problems is not None:
        rows = rows[:max_problems]
    examples: list[PreferenceExample] = []
    codes = [row["code"] for row in rows]
    for index, row in enumerate(rows):
        prompt = mbpp_prompt(row.get("prompt") or row.get("text") or "")
        task_id = f"MBPP/{row['task_id']}"
        examples.append(PreferenceExample(prompt, codes[index], 1.0, task_id))
        decoy = codes[(index + 1) % len(codes)]
        examples.append(PreferenceExample(prompt, decoy, 0.0, task_id + "#neg"))
    return examples


def collate(examples: list[PreferenceExample], tokenizer, max_length: int,
            device: str) -> dict[str, torch.Tensor]:
    ids_batch = []
    prompt_lens = []
    rewards = []
    for example in examples:
        prompt_ids = tokenizer(example.prompt, add_special_tokens=False).input_ids
        completion_ids = tokenizer(example.completion, add_special_tokens=False).input_ids
        # Leave room for at least a few completion tokens.
        prompt_ids = prompt_ids[: max_length - 8]
        room = max_length - len(prompt_ids)
        completion_ids = completion_ids[:room]
        if not completion_ids:
            completion_ids = tokenizer("pass\n", add_special_tokens=False).input_ids[:room]
        ids_batch.append(prompt_ids + completion_ids)
        prompt_lens.append(len(prompt_ids))
        rewards.append(example.reward)

    length = max(len(ids) for ids in ids_batch)
    pad_id = tokenizer.pad_token_id
    padded = [ids + [pad_id] * (length - len(ids)) for ids in ids_batch]
    return {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "prompt_lens": torch.tensor(prompt_lens, dtype=torch.long, device=device),
        "rewards": torch.tensor(rewards, dtype=torch.float32, device=device),
    }

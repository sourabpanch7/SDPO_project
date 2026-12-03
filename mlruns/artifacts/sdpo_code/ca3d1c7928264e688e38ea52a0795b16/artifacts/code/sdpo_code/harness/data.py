"""Load HumanEval and MBPP problems for baseline evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CodeProblem:
    task_id: str
    benchmark: str  # humaneval | mbpp
    prompt: str
    # HumanEval fields
    test: str = ""
    entry_point: str = ""
    # MBPP fields
    test_list: tuple[str, ...] = ()
    setup: str = ""


def load_humaneval(max_problems: int | None = None) -> list[CodeProblem]:
    from human_eval.data import read_problems

    raw = read_problems()
    problems = []
    for task_id in sorted(raw.keys(), key=lambda x: int(x.split("/")[1])):
        item = raw[task_id]
        problems.append(CodeProblem(
            task_id=task_id,
            benchmark="humaneval",
            prompt=item["prompt"],
            test=item["test"],
            entry_point=item["entry_point"],
        ))
        if max_problems is not None and len(problems) >= max_problems:
            break
    return problems


def load_mbpp(split: str = "test", max_problems: int | None = None) -> list[CodeProblem]:
    """MBPP sanitized test split (default). Prompt is built from the task text."""
    from datasets import load_dataset

    # Prefer the sanitized config used in many coding papers.
    try:
        ds = load_dataset("mbpp", "sanitized", split=split)
    except Exception:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=split)

    problems = []
    for row in ds:
        task_id = f"MBPP/{row['task_id']}"
        text = row.get("prompt") or row.get("text") or ""
        # Few-shot style single-turn prompt: description + ask for a function.
        prompt = (
            f"You are an expert Python programmer. Solve the following problem.\n"
            f"Problem: {text.strip()}\n"
            f"Write only the Python code for the solution.\n\n"
        )
        test_list = tuple(row.get("test_list") or [])
        setup = row.get("test_setup_code") or ""
        problems.append(CodeProblem(
            task_id=task_id,
            benchmark="mbpp",
            prompt=prompt,
            test_list=test_list,
            setup=setup,
        ))
        if max_problems is not None and len(problems) >= max_problems:
            break
    return problems


def load_benchmark(name: str, max_problems: int | None = None) -> list[CodeProblem]:
    name = name.lower()
    if name in ("humaneval", "human_eval", "he"):
        return load_humaneval(max_problems)
    if name in ("mbpp",):
        return load_mbpp("test", max_problems)
    raise ValueError(f"Unknown benchmark: {name}")

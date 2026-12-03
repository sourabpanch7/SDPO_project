"""Generate + sandbox-score coding benchmarks (Pass@1)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from .config import EvalConfig, GenConfig
from .data import CodeProblem, load_benchmark
from .model import generate_completion
from .sandbox import run_human_eval, run_mbpp


def score_problem(problem: CodeProblem, completion: str,
                  timeout_seconds: float) -> dict:
    if problem.benchmark == "humaneval":
        result = run_human_eval(
            problem.prompt, completion, problem.test, problem.entry_point,
            timeout_seconds=timeout_seconds,
        )
    elif problem.benchmark == "mbpp":
        result = run_mbpp(
            completion, list(problem.test_list), problem.setup,
            timeout_seconds=timeout_seconds,
        )
    else:
        raise ValueError(problem.benchmark)
    return {
        "task_id": problem.task_id,
        "benchmark": problem.benchmark,
        "passed": result.passed,
        "reward": result.reward,
        "status": result.status,
        "completion": completion,
    }


def evaluate_pass_at_1(model, tokenizer, device: str, benchmark: str,
                       gen: GenConfig, eval_cfg: EvalConfig,
                       out_dir: Path | None = None) -> dict:
    problems = load_benchmark(benchmark, eval_cfg.max_problems)
    rows = []
    samples_path = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        samples_path = out_dir / f"{benchmark}_pass1_samples.jsonl"
        samples_path.write_text("", encoding="utf-8")
    t0 = time.time()
    for problem in tqdm(problems, desc=f"{benchmark} Pass@1"):
        gen_t0 = time.time()
        completion = generate_completion(model, tokenizer, device, problem.prompt, gen)
        gen_seconds = time.time() - gen_t0
        row = score_problem(problem, completion, eval_cfg.timeout_seconds)
        row["gen_seconds"] = round(gen_seconds, 3)
        rows.append(row)
        if samples_path is not None:
            with samples_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
                handle.flush()

    n = len(rows)
    n_pass = sum(1 for row in rows if row["passed"])
    by_status: dict[str, int] = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1

    summary = {
        "benchmark": benchmark,
        "metric": "pass@1",
        "num_problems": n,
        "num_passed": n_pass,
        "pass_at_1": (n_pass / n) if n else 0.0,
        "pass_at_1_percent": round(100.0 * n_pass / n, 2) if n else 0.0,
        "status_counts": by_status,
        "wall_seconds": round(time.time() - t0, 1),
        "mean_gen_seconds": round(sum(r["gen_seconds"] for r in rows) / n, 3) if n else 0.0,
        "gen_config": asdict(gen),
        "eval_config": {
            "timeout_seconds": eval_cfg.timeout_seconds,
            "seed": eval_cfg.seed,
            "max_problems": eval_cfg.max_problems,
        },
        "model_id": getattr(model, "name_or_path", None) or "fredzzp/open-dcoder-0.5B",
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{benchmark}_pass1_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / f"{benchmark}_pass1_samples.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return summary

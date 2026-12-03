"""C-008 stage functions: rescore, evaluation, rollouts; the MLflow metric helpers of stage B (notebook cells 20 and 29) and the stage bookkeeping of the live cells.

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import csv
import dataclasses
import io
import json
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    append_jsonl, atomic_write_json, atomic_write_text, derive_seed, read_jsonl, ResolvedConfig,
    sanitize_value,
)
from .data import load_humaneval, load_mbpp_eval_items
from .grading import grade_humaneval, mbpp_reward, statistics_mean, summarize_humaneval_rows
from .model import generate_completions, LoadedModel
from .verification import STAGE_RESULTS


def relative_to_base(config: ResolvedConfig, path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(config.base_path).as_posix() if path.is_relative_to(config.base_path) else str(path)


def file_slug(config: ResolvedConfig, path: Path) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", relative_to_base(config, path).removesuffix(".jsonl").replace("/", "__"))
    return slug[-80:].lstrip("._-") or "samples"


def is_humaneval_samples_file(path: Path) -> bool:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    return str(row.get("task_id", "")).startswith("HumanEval/") and isinstance(row.get("completion"), str)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return False


def discover_legacy_sample_files(config: ResolvedConfig) -> list[Path]:
    """Old HumanEval samples: anything under BASE_PATH/runs, JSONL files directly in BASE_PATH, and the configured pair."""
    excluded = [config.path("outputs").resolve(), config.tracking_store_path.parent.resolve()]
    candidates: list[Path] = []
    legacy_root = config.path("legacy_runs")
    if legacy_root.is_dir():
        candidates.extend(legacy_root.rglob("*.jsonl"))
    if config.base_path.is_dir():
        candidates.extend(config.base_path.glob("*.jsonl"))
    for name in ("baseline_file", "candidate_file"):
        configured = config.base_relative(getattr(config.settings.rescore, name))
        if configured is not None:
            candidates.append(configured)
    found = []
    for path in candidates:
        resolved = path.resolve()
        if any(resolved.is_relative_to(root) for root in excluded) or resolved in found:
            continue
        if resolved.is_file() and is_humaneval_samples_file(resolved):
            found.append(resolved)
    return sorted(found)


def rescore_sample_file(path: Path, problems: Mapping[str, Mapping[str, Any]], timeout_seconds: float) -> dict[str, Any]:
    rows = read_jsonl(path)
    graded, unknown = [], []
    for row in rows:
        problem = problems.get(row.get("task_id"))
        if problem is None:
            unknown.append(row.get("task_id"))
            continue
        fixed = grade_humaneval(problem, row["completion"], timeout_seconds)
        legacy = grade_humaneval(problem, row["completion"], timeout_seconds, legacy=True)
        graded.append({"task_id": row["task_id"], "status_harness": row.get("status"),
                       "passed_harness": bool(row.get("passed")), "status": fixed, "passed": fixed == "pass",
                       "status_legacy": legacy, "passed_legacy": legacy == "pass"})
    summary = summarize_humaneval_rows(graded)
    with_labels = [row for row in graded if row["status_harness"] is not None]
    harness_passed = sum(row["passed_harness"] for row in graded)
    summary.update({
        "rows": len(rows),
        "unknown_task_ids": unknown[:10],
        "pass_at_1_harness": harness_passed / len(graded) if graded else float("nan"),
        "num_passed_harness": harness_passed,
        "status_counts_harness": dict(Counter(row["status_harness"] for row in with_labels)),
        "legacy_label_agreement": (sum(row["status_legacy"] == row["status_harness"] for row in with_labels) / len(with_labels))
        if with_labels else None,
    })
    summary["delta_pp_fixed_vs_harness"] = 100.0 * (summary["pass_at_1"] - summary["pass_at_1_harness"])
    return {"summary": summary, "rows": graded}


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def benchmark_items(config: ResolvedConfig, benchmark: str) -> list[dict[str, Any]]:
    items = load_humaneval() if benchmark == "humaneval" else load_mbpp_eval_items(config)
    limit = config.settings.evaluation.max_problems
    return items[:limit] if limit is not None else items


def evaluate_benchmark(lm: LoadedModel, config: ResolvedConfig, benchmark: str, *, policy: str) -> dict[str, Any]:
    """Sample, grade, and append rows; resume from the rows already written. Returns the metrics."""
    if policy not in ("baseline", "sdpo"):
        raise ValueError(f"unknown policy {policy!r}")
    evaluation, sampler = config.settings.evaluation, config.settings.sampler
    samples_path = config.run_path("eval", f"{benchmark}_{policy}_samples.jsonl")
    items = benchmark_items(config, benchmark)
    existing = read_jsonl(samples_path)
    counts = Counter(row["task_id"] for row in existing)
    incomplete = [task for task, count in counts.items() if count != evaluation.samples_per_task]
    if incomplete:
        raise RuntimeError(f"{samples_path.name} has tasks with a different sample count ({incomplete[:3]}); "
                           "change evaluation.samples_per_task back or use a new run_label")
    started, generated = time.perf_counter(), 0
    for item in items:
        if item["task_id"] in counts:
            continue
        seed = derive_seed(config.seed, "eval", benchmark, item["task_id"])
        output = generate_completions(lm, item["prompt"], evaluation.samples_per_task, sampler, seed=seed,
                                      use_adapter=policy == "sdpo")
        for index, (completion, raw) in enumerate(zip(output["completions"], output["raw_texts"])):
            if benchmark == "humaneval":
                status = grade_humaneval(item, completion, evaluation.exec_timeout_seconds)
                legacy = grade_humaneval(item, completion, evaluation.exec_timeout_seconds, legacy=True)
                extra = {"status_legacy": legacy, "passed_legacy": legacy == "pass"}
            else:
                status, extra = mbpp_reward(item, completion, evaluation.exec_timeout_seconds)["status"], {}
            append_jsonl(samples_path, {
                "task_id": item["task_id"], "benchmark": benchmark, "policy": policy, "sample_index": index,
                "passed": status == "pass", "reward": float(status == "pass"), "status": status, **extra,
                "completion": completion, "raw_completion": raw,
                "gen_seconds": round(output["seconds"] / evaluation.samples_per_task, 3),
            })
        generated += 1
        if generated % 20 == 0:
            done = len({row["task_id"] for row in read_jsonl(samples_path)})
            print(f"  {benchmark}/{policy}: {done}/{len(items)} problems, {time.perf_counter() - started:.0f}s this session")
    rows = read_jsonl(samples_path)
    wanted = {item["task_id"] for item in items}
    rows = [row for row in rows if row["task_id"] in wanted]
    metrics = summarize_humaneval_rows(rows)
    metrics.update({
        "benchmark": benchmark, "policy": policy, "metric": "pass@1",
        "complete": len({row["task_id"] for row in rows}) == len(items),
        "generation_seconds_total": sum(row["gen_seconds"] for row in rows),
        "mean_gen_seconds": statistics_mean([row["gen_seconds"] for row in rows]),
        "seconds_this_session": time.perf_counter() - started,
        "gen_config": dataclasses.asdict(sampler),
        "samples_file": str(samples_path),
    })
    metrics["pass_at_1_percent"] = round(100 * metrics["pass_at_1"], 2)
    atomic_write_json(config.run_path("eval", f"{benchmark}_{policy}_metrics.json"), sanitize_value(metrics))
    return metrics


def run_rollouts(lm: LoadedModel, config: ResolvedConfig, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rollout, sampler = config.settings.rollout, config.settings.sampler
    path = config.run_path("rollouts", "mbpp_train_rollouts.jsonl")
    done = {row["task_id"] for row in read_jsonl(path)}
    started, generated = time.perf_counter(), 0
    for item in items:
        if item["task_id"] in done:
            continue
        prompt_tokens = len(lm.tokenizer(item["prompt"], add_special_tokens=False).input_ids)
        if prompt_tokens > rollout.max_prompt_tokens:
            append_jsonl(path, {"task_id": item["task_id"], "skipped": "prompt_too_long", "prompt_tokens": prompt_tokens})
            continue
        output = generate_completions(lm, item["prompt"], rollout.group_size, sampler,
                                      seed=derive_seed(config.seed, "rollout", item["task_id"]),
                                      use_adapter=False, steps=rollout.steps)
        results = [mbpp_reward(item, completion, rollout.exec_timeout_seconds) for completion in output["completions"]]
        rewards = [result["fraction"] if rollout.reward == "fraction" else float(result["status"] == "pass")
                   for result in results]
        append_jsonl(path, {
            "task_id": item["task_id"], "prompt": item["prompt"], "prompt_ids": output["prompt_ids"],
            "completion_ids": output["completion_ids"], "completions": output["completions"], "rewards": rewards,
            "statuses": [result["status"] for result in results], "tests_passed": [result["passed"] for result in results],
            "tests_total": results[0]["total"], "gen_seconds": round(output["seconds"], 3),
        })
        generated += 1
        if generated % 10 == 0:
            print(f"  rollouts: {len(done) + generated}/{len(items)} prompts, {time.perf_counter() - started:.0f}s this session")
    rows = [row for row in read_jsonl(path) if row["task_id"] in {item["task_id"] for item in items}]
    used = [row for row in rows if not row.get("skipped")]
    all_rewards = [reward for row in used for reward in row["rewards"]]
    summary = {
        "prompts": len(items),
        "prompts_done": len(rows),
        "complete": len(rows) == len(items),
        "prompts_skipped_too_long": sum(1 for row in rows if row.get("skipped")),
        "group_size": rollout.group_size,
        "mean_reward": statistics_mean(all_rewards),
        "sample_pass_rate": statistics_mean([float(status == "pass") for row in used for status in row["statuses"]]),
        "group_any_pass_rate": statistics_mean([float("pass" in row["statuses"]) for row in used]),
        "groups_with_preference": sum(1 for row in used if max(row["rewards"]) > min(row["rewards"])),
        "mean_gen_seconds_per_prompt": statistics_mean([row["gen_seconds"] for row in used]),
        "seconds_this_session": time.perf_counter() - started,
        "rollouts_file": str(path),
    }
    atomic_write_json(config.run_path("rollouts", "rollout_summary.json"), sanitize_value(summary))
    return summary


def eval_metrics_for_mlflow(metrics: Mapping[str, Any]) -> dict[str, float]:
    selected = {key: metrics[key] for key in ("pass_at_1", "pass_at_1_legacy", "num_passed", "num_passed_legacy",
                                              "num_problems", "samples_per_task", "pass_at_5", "pass_at_10",
                                              "mean_gen_seconds", "generation_seconds_total", "seconds_this_session")
                if metrics.get(key) is not None}
    for suffix in ("", "_legacy"):
        interval = metrics.get(f"pass_at_1{suffix}_ci95")
        if interval:
            selected[f"pass_at_1{suffix}_ci95_low"], selected[f"pass_at_1{suffix}_ci95_high"] = interval
        selected.update({f"status_counts{suffix}_{name}": count for name, count in (metrics.get(f"status_counts{suffix}") or {}).items()})
    if "pass_at_1_legacy" in metrics:
        selected["delta_pp_fixed_vs_legacy"] = 100 * (metrics["pass_at_1"] - metrics["pass_at_1_legacy"])
    return selected


def eval_params(config: ResolvedConfig, lm: LoadedModel | None) -> dict[str, Any]:
    return {**{f"sampler.{name}": value for name, value in dataclasses.asdict(config.settings.sampler).items()},
            "samples_per_task": config.settings.evaluation.samples_per_task, "model_commit": lm.commit if lm else None,
            "dtype": lm.dtype_name if lm else None}


@dataclass
class StageLog:
    """Stage bookkeeping for the live cells (was log_stage / stage_enabled / mark_stage in the tracking cell).

    `log` sends a record through the tracking logger when tracking is set up. A logging failure is printed and kept in
    `error` (the final report raises it), and it never discards the stage's own files.
    """

    config: ResolvedConfig
    logger: Any = None
    runs: list = field(default_factory=list)
    error: BaseException | None = None

    def log(self, record: Mapping[str, Any], artifacts: Sequence[Any] = ()) -> str | None:
        if self.logger is None:
            print(f"  not logged to MLflow ({record['run_name']}): tracking is not set up")
            return None
        try:
            run_id = self.logger(record, artifacts)
        except Exception as exc:
            self.error = self.error or exc
            print(f"  MLflow logging FAILED for {record['run_name']}: {type(exc).__name__}: {exc}")
            return None
        status = self.runs[-1]["status"] if self.runs else "?"
        print(f"  MLflow run {record['run_name']}: {status} ({run_id})")
        return run_id

    def enabled(self, stage: str) -> bool:
        return bool(getattr(self.config.settings.stages, stage))

    def mark(self, stage: str, status: str, detail: str = "", **result: Any) -> None:
        STAGE_RESULTS[stage] = {"status": status, "detail": detail, **result}
        print(f"[{stage}] {status}" + (f": {detail}" if detail else ""))

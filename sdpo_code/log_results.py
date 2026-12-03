"""Log the attached Colab results of the code track to the `sdpo_code` MLflow experiment, with full lineage.

    python -m sdpo_code.log_results                 # mlflow.db and mlruns/ at the repository root
    python -m sdpo_code.log_results --db other/mlflow.db --relog

Runs written (in the order they happened):

    baseline_quick                 8-problem smoke of the first harness (16 steps for 256 tokens, T 0.2); superseded
      rescore-...baseline_quick... its HumanEval samples re-graded with the fixed grader (stage R of the notebook)
    baseline                       full HumanEval + MBPP with the first harness (24 steps, T 0.7): 0 %; superseded
      rescore-...baseline...       its HumanEval samples re-graded: still 0 %, the samples are broken output
    baseline_p2                    HumanEval with the official Open-dLLM p2 recipe: 27/164 = 16.46 % (legacy grader;
                                   the samples were not uploaded, so it cannot be re-graded here)
    sdpo_lora_stage1               parent of the stage-1 LoRA-SDPO adapter
      stage1-train                 400 steps, beta 0.5, LoRA r16/alpha 32 on q/k/v/o; the adapter as artifacts
      stage1-eval-humaneval        p2 recipe with the adapter: 33/164 = 20.12 % with the legacy grader
      rescore-stage1_humaneval_partial   fixed grader: 40/164 = 24.39 % (legacy labels reproduced 164/164)

The rescore runs call sdpo_code.colab.stages.rescore_sample_file and log the record of the notebook's stage R
(sdpo_code.colab.tracking.stage_record). Every run carries the code that produced it under `code/` with a SHA-256
manifest. Times come from the Colab files where they exist (tar member mtimes); runs without a recorded time are
logged at logging time and tagged `timestamps_source`.

The experiment's artifact root is stored relative to the database (mlruns/artifacts/sdpo_code), so the store opens on
any machine: start `mlflow ui --backend-store-uri sqlite:///mlflow.db` in the folder that holds mlflow.db.
Logging is idempotent: a run whose inputs are already logged (same `source_digest`) is skipped unless --relog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_DIR.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sdpo_code.colab.config import atomic_write_json, file_sha256, resolve_config, sanitize_value  # noqa: E402
from sdpo_code.colab.data import load_humaneval  # noqa: E402
from sdpo_code.colab.grading import GRADER_VERSION  # noqa: E402
from sdpo_code.colab.stages import file_slug, relative_to_base, rescore_sample_file, write_rows_csv  # noqa: E402
from sdpo_code.colab.tracking import stage_record  # noqa: E402

EXPERIMENT = "sdpo_code"
LOGGER_VERSION = "1"
RESULTS_DIR = PACKAGE_DIR / "results" / "colab_results"
DEFAULT_DB = REPOSITORY_ROOT / "mlflow.db"
SOURCE_USER = "spanchanan"
EXEC_TIMEOUT_SECONDS = 8.0
EXPERIMENT_NOTE = """# sdpo_code: SDPO for code generation with Open-dCoder-0.5B

LoRA-SDPO on the masked diffusion code model `fredzzp/open-dcoder-0.5B`, Colab T4, HumanEval pass@1 with the official
Open-dLLM `p2` sampler (128 steps, 128 tokens, T 0.8, top_p 0.95, top_k 200, seed 0).

| Run | HumanEval pass@1 | Note |
|---|---|---|
| `baseline` (first harness) | 0/164 | broken sampling (24 steps for 256 tokens); superseded |
| `baseline_p2` | 27/164 = 16.46 % | legacy grader; samples not uploaded, not re-graded |
| `stage1-eval-humaneval` | 33/164 = 20.12 % | legacy grader |
| `rescore-stage1_humaneval_partial` | **40/164 = 24.39 %** | fixed grader on the same samples |

The legacy grader ran `prompt + completion.lstrip()`, which turns a code-first completion into an IndentationError,
so 16.46 -> 20.12 is not a like-for-like comparison until the baseline p2 samples are re-graded. Published Open-dCoder
numbers: HumanEval 20.8, MBPP 16.7 (pass@1). Each run's `code/` artifact holds the code that produced it; runs A/B were
made by an earlier revision of the harness (see the `code_note` tag).

New runs from `sdpo_code/notebooks/sdpo_code_colab_execution.ipynb` land here too (decision D-C2: experiment
`sdpo_code`)."""

HARNESS_CODE_NOTE = ("snapshot of the current harness; this run was produced by an earlier revision (the first "
                     "sampler call, before the p2 port), so the code differs from what ran")


# ---------------------------------------------------------------- store helpers


def load_mlflow():
    import mlflow
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    return mlflow, MlflowClient, Metric, Param


def ms(moment: datetime | float) -> int:
    if isinstance(moment, datetime):
        return int(moment.timestamp() * 1000)
    return int(moment * 1000)


def ensure_experiment(client: Any, db_path: Path, name: str, note: str, tags: dict[str, str]) -> str:
    """Get or create the experiment and keep its artifact root relative to the database's folder."""
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    with sqlite3.connect(db_path) as connection:  # MLflow stores every local root as an absolute path
        connection.execute("UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                           (f"mlruns/artifacts/{name}", int(experiment_id)))
        connection.execute("UPDATE experiments SET artifact_location = 'mlruns/0' WHERE experiment_id = 0")
    client.set_experiment_tag(experiment_id, "mlflow.note.content", note)
    for key, value in tags.items():
        client.set_experiment_tag(experiment_id, key, value)
    return experiment_id


def find_run(client: Any, experiment_id: str, run_name: str, digest: str, parent: str | None = None) -> str | None:
    """A finished run with this name and digest under this parent (None: a top-level run)."""
    runs = client.search_runs([experiment_id], filter_string=f"tags.source_digest = '{digest}'", max_results=50)
    for run in runs:
        if (run.info.run_name == run_name and run.info.status == "FINISHED"
                and run.data.tags.get("mlflow.parentRunId") == parent):
            return run.info.run_id
    return None


def code_snapshot(paths: list[Path], folder: Path) -> tuple[Path, str]:
    """Copy the code files (relative to the repository root) into folder/code with a SHA-256 manifest."""
    target = folder / "code"
    manifest = {}
    for path in sorted(set(paths)):
        relative = path.resolve().relative_to(REPOSITORY_ROOT)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest[relative.as_posix()] = file_sha256(path)
    combined = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (target / "MANIFEST.json").write_text(json.dumps({"code_sha256": combined, "files": manifest}, indent=2))
    return target, combined


class RunLogger:
    """Log finished runs with their original times; artifacts go next to the database (relative root)."""

    def __init__(self, db_path: Path, *, relog: bool = False) -> None:
        self.mlflow, MlflowClient, self.Metric, self.Param = load_mlflow()
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = MlflowClient(tracking_uri=f"sqlite:///{self.db_path.as_posix()}")
        self.relog = relog
        self.logged: list[dict] = []

    def digest(self, name: str, inputs: Any) -> str:
        return hashlib.sha256(json.dumps({"logger": LOGGER_VERSION, "name": name, "inputs": inputs},
                                         sort_keys=True, default=str).encode()).hexdigest()

    def existing(self, experiment_id: str, name: str, inputs: Any, parent: str | None = None) -> str | None:
        return None if self.relog else find_run(self.client, experiment_id, name, self.digest(name, inputs), parent)

    def log(self, experiment_id: str, *, name: str, start_ms: int, end_ms: int, params: dict, metrics: dict,
            tags: dict, artifacts: list, digest_inputs: Any, parent: str | None = None, status: str = "FINISHED") -> str:
        digest = self.digest(name, digest_inputs)
        existing = None if self.relog else find_run(self.client, experiment_id, name, digest, parent)
        if existing:
            self.logged.append({"run_name": name, "run_id": existing, "status": "ALREADY LOGGED"})
            return existing
        all_tags = {"mlflow.user": SOURCE_USER, "source_digest": digest, "logged_by": "sdpo_code.log_results",
                    "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **tags}
        if parent:
            all_tags["mlflow.parentRunId"] = parent
        run = self.client.create_run(experiment_id, start_time=start_ms,
                                     tags={k: str(v) for k, v in all_tags.items() if v is not None}, run_name=name)
        run_id = run.info.run_id
        try:
            params = [self.Param(k, str(v)) for k, v in params.items() if v is not None]
            for start in range(0, len(params), 100):
                self.client.log_batch(run_id, params=params[start:start + 100], synchronous=True)
            points = [self.Metric(k, float(v), end_ms, 0) for k, v in metrics.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v]
            for start in range(0, len(points), 1000):
                self.client.log_batch(run_id, metrics=points[start:start + 1000], synchronous=True)
            from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository

            repository = LocalArtifactRepository(str(self.db_path.parent / run.info.artifact_uri))
            for path, folder in artifacts:
                path = Path(path)
                if path.is_dir():
                    repository.log_artifacts(str(path), folder)
                else:
                    repository.log_artifact(str(path), folder)
            self.client.set_terminated(run_id, status=status, end_time=end_ms)
        except BaseException:
            self.client.set_terminated(run_id, status="FAILED")
            raise
        self.logged.append({"run_name": name, "run_id": run_id, "status": status})
        return run_id


def tar_mtimes(archive: Path) -> dict[str, float]:
    with tarfile.open(archive) as tar:
        return {member.name: member.mtime for member in tar.getmembers() if member.isfile()}


# ---------------------------------------------------------------- records


def benchmark_metrics(entry: dict) -> dict[str, float]:
    """One benchmark of a harness summary as metrics, prefixed with the benchmark name."""
    name = entry["benchmark"]
    metrics = {f"{name}_{key}": entry[key] for key in ("pass_at_1", "pass_at_1_percent", "num_passed", "num_problems",
                                                       "wall_seconds", "mean_gen_seconds") if entry.get(key) is not None}
    metrics.update({f"{name}_status_{status}": count for status, count in (entry.get("status_counts") or {}).items()})
    return metrics


def summary_params(summary: dict) -> dict[str, Any]:
    first = summary["benchmarks"][0]
    params = {"model_id": first["model_id"], "benchmarks": ",".join(b["benchmark"] for b in summary["benchmarks"])}
    params.update({f"gen.{key}": value for key, value in first["gen_config"].items()})
    params.update({f"eval.{key}": value for key, value in first["eval_config"].items()})
    params.update({f"runtime.{key}": value for key, value in summary.get("runtime", {}).items()})
    return params


def published_metrics(summary: dict) -> dict[str, float]:
    reference = summary.get("published_open_dcoder_reference") or {}
    return {f"published_{key}": value for key, value in reference.items() if isinstance(value, (int, float))}


def check_metrics_files(summary: dict, folder: Path) -> None:
    """Each benchmark entry of a summary must equal its <benchmark>_pass1_metrics.json."""
    for entry in summary["benchmarks"]:
        path = folder / f"{entry['benchmark']}_pass1_metrics.json"
        if path.is_file() and json.loads(path.read_text()) != entry:
            raise ValueError(f"{path} differs from the matching entry of the summary")


def check_samples(samples: Path, entry: dict) -> None:
    rows = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = sum(bool(row.get("passed")) for row in rows)
    if len(rows) != entry["num_problems"] or passed != entry["num_passed"]:
        raise ValueError(f"{samples.name}: {passed}/{len(rows)} passed, metrics say {entry['num_passed']}/{entry['num_problems']}")


# ---------------------------------------------------------------- the code results


def log_code_results(db_path: Path = DEFAULT_DB, results_dir: Path = RESULTS_DIR, *, relog: bool = False) -> list[dict]:
    logger = RunLogger(db_path, relog=relog)
    experiment_id = ensure_experiment(logger.client, logger.db_path, EXPERIMENT, EXPERIMENT_NOTE, {
        "track": "code", "model": "fredzzp/open-dcoder-0.5B", "benchmark": "HumanEval pass@1 (p2 sampler)",
        # MLflow 3 opens an experiment in its GenAI (traces) view unless it is marked as model development.
        "mlflow.experimentKind": "custom_model_development",
        "code": "sdpo_code (harness, colab, scripts, notebooks)",
        "store_layout": "artifacts in mlruns/artifacts/sdpo_code next to mlflow.db",
    })
    results_dir = Path(results_dir).resolve()
    archive_times = tar_mtimes(results_dir / "sdpo_code_results.tar.gz")
    lora_times = tar_mtimes(results_dir / "sdpo_lora_stage1.tar.gz")
    harness_code = sorted((PACKAGE_DIR / "harness").glob("*.py"))
    driver_code = [PACKAGE_DIR / "scripts" / "colab_run.py", PACKAGE_DIR / "notebooks" / "sdpo_code_colab_baseline.ipynb"]
    rescore_code = [PACKAGE_DIR / "colab" / name for name in ("config.py", "grading.py", "data.py", "stages.py", "tracking.py")]
    rescore_code += [PACKAGE_DIR / "notebooks" / "sdpo_code_colab_execution.ipynb", Path(__file__).resolve()]
    config = resolve_config(base_path=results_dir, environ={})
    problems = {problem["task_id"]: problem for problem in load_humaneval()}
    run_ids: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)

        def rescore(samples: Path, parent: str, source_label: str) -> str:
            """Stage R of sdpo_code_colab_execution.ipynb on one sample file, with the notebook's record."""
            slug = file_slug(config, samples)
            name = f"rescore-{slug}"[:120]
            inputs = {"samples": file_sha256(samples), "grader": GRADER_VERSION}
            existing = logger.existing(experiment_id, name, inputs, parent)
            if existing:
                logger.logged.append({"run_name": name, "run_id": existing, "status": "ALREADY LOGGED"})
                return existing
            started = time.time()
            result = rescore_sample_file(samples, problems, EXEC_TIMEOUT_SECONDS)
            summary = result["summary"]
            summary.update({"source_file": relative_to_base(config, samples), "source_sha256": file_sha256(samples),
                            "grader": GRADER_VERSION, "seconds": round(time.time() - started, 1)})
            work = scratch / name
            work.mkdir()
            json_path, csv_path = work / f"{slug}.json", work / f"{slug}_per_task.csv"
            atomic_write_json(json_path, sanitize_value(summary))
            write_rows_csv(csv_path, result["rows"], ["task_id", "status_harness", "status_legacy", "status", "passed"])
            metrics = {key: summary[key] for key in ("pass_at_1", "pass_at_1_legacy", "pass_at_1_harness", "num_passed",
                                                     "num_passed_legacy", "num_passed_harness", "num_problems",
                                                     "delta_pp_fixed_vs_harness", "legacy_label_agreement")
                       if summary.get(key) is not None}
            for prefix in ("status_counts", "status_counts_legacy", "status_counts_harness"):
                metrics.update({f"{prefix}_{status}": count for status, count in (summary.get(prefix) or {}).items()})
            record = stage_record(config, "rescore", name, metrics=metrics, include_config=False,
                                  params={"source_file": summary["source_file"], "rows": summary["rows"]},
                                  tags={"source_sha256": summary["source_sha256"]})
            record["tags"]["pipeline"] = "attached-results"
            return logger.log(
                experiment_id, name=name, start_ms=ms(started), end_ms=ms(time.time()),
                params={**record["params"], "exec_timeout_seconds": EXEC_TIMEOUT_SECONDS},
                metrics=record["metrics"],
                tags={**record["tags"], "track": "code", "source_run": source_label, "code_sha256": code_sha_rescore,
                      "mlflow.source.name": "sdpo_code/notebooks/sdpo_code_colab_execution.ipynb (stage R)",
                      "mlflow.source.type": "NOTEBOOK", "record_code": "sdpo_code.colab.tracking.stage_record",
                      "timestamps_source": "time of re-grading (this logger ran stage R)"},
                artifacts=[(json_path, None), (csv_path, None), (samples, "source"), (rescore_code_dir, "code")],
                digest_inputs=inputs, parent=parent)

        rescore_code_dir, code_sha_rescore = code_snapshot(rescore_code, scratch / "rescore-code")

        # A and B: the first harness (before the p2 port). Superseded, kept for the record.
        for run_name, note in (("baseline_quick", "8-problem smoke of the first harness"),
                               ("baseline", "full benchmark with the first harness")):
            folder = results_dir / "runs" / run_name
            summary = json.loads((folder / "baseline_summary.json").read_text())
            check_metrics_files(summary, folder)
            for entry in summary["benchmarks"]:
                check_samples(folder / f"{entry['benchmark']}_pass1_samples.jsonl", entry)
            metrics = {key: value for entry in summary["benchmarks"] for key, value in benchmark_metrics(entry).items()}
            metrics.update(published_metrics(summary))
            first_done = archive_times[f"runs/{run_name}/humaneval_pass1_metrics.json"]
            end = archive_times[f"runs/{run_name}/baseline_summary.json"]
            if run_name == "baseline":
                start = archive_times["colab_jobs/last_pid.txt"]
            else:
                start = first_done - summary["benchmarks"][0]["wall_seconds"]
            work = scratch / run_name
            work.mkdir()
            code_dir, code_sha = code_snapshot([*harness_code, PACKAGE_DIR / "scripts" / "00_baseline_eval.py", *driver_code], work)
            artifacts = [(path, None) for path in sorted(folder.iterdir()) if path.is_file()] + [(code_dir, "code")]
            tags = {"family": "eval", "policy": "baseline", "track": "code", "harness": "first (pre-p2) sampler call",
                    "valid": "false", "superseded_by": "baseline_p2", "code_sha256": code_sha, "code_note": HARNESS_CODE_NOTE,
                    "mlflow.source.name": "sdpo_code/scripts/00_baseline_eval.py", "mlflow.source.type": "LOCAL",
                    "timestamps_source": "Colab file mtimes in sdpo_code_results.tar.gz (UTC)",
                    "mlflow.note.content": f"{note}: {summary['benchmarks'][0]['gen_config']}. BASELINE_NOTES.md: do not cite."}
            if run_name == "baseline":
                log_text = (results_dir / "colab_jobs" / "log.txt").read_text(encoding="utf-8")
                tags["command"] = log_text.splitlines()[1].strip("= ").strip()
                artifacts += [(results_dir / "colab_jobs" / name, "colab_jobs")
                              for name in ("log.txt", "last_pid.txt", "last_exit_code.txt")]
                artifacts.append((results_dir / "BASELINE_NOTES.md", None))
            parent = logger.log(experiment_id, name=run_name, start_ms=ms(start), end_ms=ms(end),
                                params={"run_name": run_name, **summary_params(summary)}, metrics=metrics, tags=tags,
                                artifacts=artifacts,
                                digest_inputs={"summary": file_sha256(folder / "baseline_summary.json")})
            run_ids[run_name] = parent
            rescore(folder / "humaneval_pass1_samples.jsonl", parent, run_name)

        # C: the p2 baseline (official Open-dLLM recipe). Only metrics were uploaded.
        p2_summary_path = results_dir / "baseline_p2_summary.json"
        p2 = json.loads(p2_summary_path.read_text())
        check_metrics_files(p2, results_dir)  # humaneval_pass1_metrics.json at the top of colab_results is this run's
        now = ms(time.time())
        work = scratch / "baseline_p2"
        work.mkdir()
        code_dir, code_sha = code_snapshot([*harness_code, PACKAGE_DIR / "scripts" / "00_baseline_eval.py", *driver_code], work)
        metrics = {k: v for entry in p2["benchmarks"] for k, v in benchmark_metrics(entry).items()}
        metrics.update(published_metrics(p2))
        run_ids["baseline_p2"] = logger.log(
            experiment_id, name="baseline_p2", start_ms=now, end_ms=now,
            params={"run_name": "baseline_p2", **summary_params(p2)}, metrics=metrics,
            tags={"family": "eval", "policy": "baseline", "track": "code", "harness": "p2 (official Open-dLLM eval recipe)",
                  "grader": "legacy (prompt + completion.lstrip())", "valid": "true",
                  "regrade": "not possible: humaneval_pass1_samples.jsonl of this run was not uploaded",
                  "code_sha256": code_sha, "mlflow.source.name": "sdpo_code/scripts/00_baseline_eval.py",
                  "mlflow.source.type": "LOCAL",
                  "timestamps_source": "not recorded (BASELINE_NOTES.md dates the run 2026-11-26); logged at logging time",
                  "mlflow.note.content": "HumanEval pass@1 27/164 = 16.46 % with the p2 recipe (README 20.8 used extra "
                                         "hyper-parameter search; run_eval.sh reproductions land near 17 %)."},
            artifacts=[(p2_summary_path, None), (results_dir / "humaneval_pass1_metrics.json", None),
                       (results_dir / "BASELINE_NOTES.md", None), (code_dir, "code")],
            digest_inputs={"summary": file_sha256(p2_summary_path)})

        # D: stage-1 LoRA-SDPO: train, evaluate, re-grade.
        lora_dir = scratch / "lora"
        with tarfile.open(results_dir / "sdpo_lora_stage1.tar.gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and ".." not in Path(m.name).parts
                       and not Path(m.name).is_absolute()]
            try:
                tar.extractall(lora_dir, members=members, filter="data")
            except TypeError:  # Python without tarfile extraction filters
                tar.extractall(lora_dir, members=members)
        train_summary_path = lora_dir / "sdpo_lora_stage1" / "train_summary.json"
        train_summary = json.loads(train_summary_path.read_text())
        adapter_config = json.loads((lora_dir / "sdpo_lora_stage1" / "lora" / "adapter_config.json").read_text())
        train_end = ms(max(lora_times.values()))
        stage1_eval_path = results_dir / "stage1_humaneval_summary.json"
        stage1_eval = json.loads(stage1_eval_path.read_text())
        if json.loads((results_dir / "stage1_humaneval_pass1_metrics.json").read_text()) != stage1_eval["benchmarks"][0]:
            raise ValueError("stage1_humaneval_pass1_metrics.json differs from stage1_humaneval_summary.json")
        stage1_samples = results_dir / "stage1_humaneval_partial.jsonl"
        check_samples(stage1_samples, stage1_eval["benchmarks"][0])

        work = scratch / "stage1-parent"
        work.mkdir()
        code_dir, code_sha = code_snapshot([PACKAGE_DIR / "scripts" / "01_train_sdpo_lora.py",
                                            PACKAGE_DIR / "scripts" / "00_baseline_eval.py", *driver_code], work)
        parent = logger.log(
            experiment_id, name="sdpo_lora_stage1", start_ms=train_end, end_ms=train_end,
            params={"model_id": adapter_config["base_model_name_or_path"], "adapter": "LoRA",
                    "lora.r": adapter_config["r"], "lora.alpha": adapter_config["lora_alpha"],
                    "lora.target_modules": ",".join(sorted(adapter_config["target_modules"])),
                    "train.beta": train_summary["beta"], "train.steps": train_summary["steps"]},
            metrics={"humaneval_pass_at_1_legacy_grader": stage1_eval["benchmarks"][0]["pass_at_1"]},
            tags={"family": "pipeline", "track": "code", "policy": "sdpo", "code_sha256": code_sha,
                  "mlflow.source.name": "sdpo_code/scripts/colab_run.py", "mlflow.source.type": "LOCAL",
                  "mlflow.note.content": "Stage-1 LoRA-SDPO: training, the HumanEval evaluation with the adapter, and "
                                         "its re-grade with the fixed grader are nested runs."},
            artifacts=[(code_dir, "code")],
            digest_inputs={"train": file_sha256(train_summary_path), "eval": file_sha256(stage1_eval_path)})
        run_ids["sdpo_lora_stage1"] = parent

        work = scratch / "stage1-train"
        work.mkdir()
        code_dir, code_sha = code_snapshot([*harness_code, PACKAGE_DIR / "scripts" / "01_train_sdpo_lora.py",
                                            PACKAGE_DIR / "scripts" / "colab_run.py"], work)
        train_params = {f"train.{k}": v for k, v in train_summary.items() if not isinstance(v, float) or k in ("beta", "lr")}
        train_params.pop("train.adapter_dir", None)
        train_params.update({f"lora.{k}": (",".join(sorted(v)) if isinstance(v, list) else v)
                             for k, v in adapter_config.items()
                             if k in ("r", "lora_alpha", "lora_dropout", "target_modules", "bias", "use_dora", "use_rslora",
                                      "task_type", "base_model_name_or_path", "peft_type", "init_lora_weights")})
        train_params["adapter_dir_on_colab"] = train_summary.get("adapter_dir")
        logger.log(
            experiment_id, name="stage1-train", start_ms=train_end, end_ms=train_end, params=train_params,
            metrics={k: v for k, v in train_summary.items() if k.startswith("loss_")} | {
                "num_examples": train_summary["num_examples"], "steps": train_summary["steps"],
                "epochs_approx": train_summary["steps"] * train_summary["batch_size"] / train_summary["num_examples"]},
            tags={"family": "train", "track": "code", "policy": "sdpo", "code_sha256": code_sha,
                  "mlflow.source.name": "sdpo_code/scripts/01_train_sdpo_lora.py", "mlflow.source.type": "LOCAL",
                  "timestamps_source": "adapter file mtimes in sdpo_lora_stage1.tar.gz (end of training; start not recorded)",
                  "reward_executor_note": "training rewards came from the harness executor; see the grader caveat"},
            artifacts=[(train_summary_path, None), (lora_dir / "sdpo_lora_stage1" / "lora", "adapter"), (code_dir, "code")],
            digest_inputs={"train": file_sha256(train_summary_path),
                           "adapter": file_sha256(lora_dir / "sdpo_lora_stage1" / "lora" / "adapter_model.safetensors")},
            parent=parent)

        work = scratch / "stage1-eval"
        work.mkdir()
        code_dir, code_sha = code_snapshot([*harness_code, PACKAGE_DIR / "scripts" / "00_baseline_eval.py", *driver_code], work)
        now = ms(time.time())
        metrics = benchmark_metrics(stage1_eval["benchmarks"][0])
        metrics.update(published_metrics(stage1_eval))
        logger.log(
            experiment_id, name="stage1-eval-humaneval", start_ms=now, end_ms=now,
            params={**summary_params(stage1_eval), "adapter": "sdpo_lora_stage1/lora"},
            metrics=metrics,
            tags={"family": "eval", "policy": "sdpo", "track": "code", "grader": "legacy (prompt + completion.lstrip())",
                  "harness": "p2 (official Open-dLLM eval recipe)", "code_sha256": code_sha,
                  "mlflow.source.name": "sdpo_code/scripts/00_baseline_eval.py --adapter", "mlflow.source.type": "LOCAL",
                  "timestamps_source": "not recorded; logged at logging time (wall_seconds holds the duration)",
                  "samples_note": "stage1_humaneval_partial.jsonl holds all 164 rows despite its name"},
            artifacts=[(stage1_eval_path, None), (results_dir / "stage1_humaneval_pass1_metrics.json", None),
                       (stage1_samples, None), (code_dir, "code")],
            digest_inputs={"summary": file_sha256(stage1_eval_path), "samples": file_sha256(stage1_samples)},
            parent=parent)
        rescore(stage1_samples, parent, "stage1-eval-humaneval")
        # The parent spans its children (the evaluation and the re-grade were logged after the training time).
        children = logger.client.search_runs([experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent}'")
        latest = max([run.info.end_time or 0 for run in children] + [train_end])
        if latest > (logger.client.get_run(parent).info.end_time or 0):
            logger.client.set_terminated(parent, status="FINISHED", end_time=latest)
    return logger.logged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite store (artifacts go to mlruns/ next to it)")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="the downloaded colab_results folder")
    parser.add_argument("--relog", action="store_true", help="log again even when the same inputs are already logged")
    args = parser.parse_args(argv)
    for entry in log_code_results(args.db, args.results, relog=args.relog):
        print(f"{entry['status']:<15} {entry['run_name']:<45} {entry['run_id']}")


if __name__ == "__main__":
    main()

"""Log the attached Colab results of the DNA track to the `sdpo_dna` MLflow experiment, with full lineage.

    python -m sdpo_dna.log_results                  # mlflow.db and mlruns/ at the repository root
    python -m sdpo_dna.log_results --db other/mlflow.db --relog

Runs written (one parent per seed, nested runs per checkpoint, then the seed summary):

    jax-tpu-seed<s>                      parent: device, dataset, configuration; final (stage 3) metrics
      seed<s>-pretrained                 evaluation of the pretrained model (scripts/03_evaluate.py)
      seed<s>-stage1 / -stage2 / -stage3 training configuration, the stage-1 loss curve from the Colab log,
                                         evaluation metrics (scripts/04_train_stage.py or 06_run_more_seeds...)
    dna_25112026151856                   the seed-averaged summary, logged with sdpo_dna.colab.tracking's
                                         create_mlflow_run.py contract (the run of the reference mlflow.db)

Every run carries the code that produced it under `code/` (module files and the script, with a SHA-256 manifest),
its slice of the Colab log, the metrics JSON and generated sequences, and the Tier-0 diagnostics of
sdpo_dna.colab.improvements.diagnostics on those sequences. Start and end times come from the Colab files
(stage_config.json is written when a stage starts, the metrics JSON when its evaluation ends).

The experiment's artifact root is stored relative to the database (mlruns/artifacts/sdpo_dna), so the store opens
on any machine: start `mlflow ui --backend-store-uri sqlite:///mlflow.db` in the folder that holds mlflow.db.
Logging is idempotent: a run whose inputs are already logged (same `source_digest`) is skipped unless --relog.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import re
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_DIR.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sdpo_dna.colab.improvements.diagnostics import diagnostics_report  # noqa: E402
from sdpo_dna.colab.tracking import SDPO_PAPER_DNA, seed_summary_record, validate_seed_summary  # noqa: E402

EXPERIMENT = "sdpo_dna"
LOGGER_VERSION = "1"
RESULTS_DIR = PACKAGE_DIR / "results" / "colab_results"
DEFAULT_DB = REPOSITORY_ROOT / "mlflow.db"
RELATIVE_ARTIFACT_ROOT = f"mlruns/artifacts/{EXPERIMENT}"
SOURCE_USER = "spanchanan"
EVAL_METRICS = ("pred_activity_median", "pred_activity_mean", "atac_acc_percent", "kmer3_corr", "jaspar_corr",
                "app_log_lik_median", "app_log_lik_mean", "num_sequences")
# The reference run of the original mlflow.db (experiment 'SDPO'), created by create_mlflow_run.py; it is carried over
# into 'sdpo_dna' with its name, times and parameters.
REFERENCE_SUMMARY_RUN = {
    "run_id": "7f4a38120ed049e4b5d106bf26f57976",
    "created_utc": datetime(2026, 11, 25, 15, 18, 56, 317070, tzinfo=timezone.utc),
    "start_ms": 1795619937609,
    "end_ms": 1795619938201,
    "python_version": "3.14.10",
    "source": "create_mlflow_run.py",
}
EXPERIMENT_NOTE = """# sdpo_dna: SDPO for DNA enhancer design

Reproduction of the DNA experiment (paper Table 1, row SDPO) of *Discrete Diffusion Trajectory Alignment via Stepwise
Decomposition* (Han et al., ICLR 2026, arXiv 2507.04832) with the JAX port in `sdpo_dna/jax_sdpo`, run on a Colab
TPU v5 lite for seeds 0, 1 and 2 (three stages each, paper Table 5 settings).

* `jax-tpu-seed<s>` parents hold one seed each; nested runs are the pretrained model and stages 1-3.
* `dna_25112026151856` is the 3-seed summary (mean and population std; the reference mlflow.db's run).
* Paper: Pred-Activity 6.30, ATAC-Acc 94.8 %, 3-mer corr 0.900, App-Log-Lik -246. Mean over seeds:
  5.766 +/- 0.281, 96.51 +/- 1.35 %, 0.928 +/- 0.010, -255.99 +/- 2.91.
* JASPAR correlation was not run (it needs gReLU), so `jaspar_corr` is absent.
* Each run's `code/` artifact holds the module files and script that produced it.

New runs from `sdpo_dna/notebooks/*.ipynb` land here too (decision D2: experiment `sdpo_dna`)."""


# ---------------------------------------------------------------- store helpers


def load_mlflow():
    import mlflow
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param, RunTag

    return mlflow, MlflowClient, Metric, Param, RunTag


def ms(moment: datetime | float) -> int:
    if isinstance(moment, datetime):
        return int(moment.timestamp() * 1000)
    return int(moment * 1000)


def ensure_experiment(client: Any, db_path: Path, name: str, note: str, tags: dict[str, str]) -> str:
    """Get or create the experiment and keep its artifact root relative to the database's folder."""
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    relative = f"mlruns/artifacts/{name}"
    with sqlite3.connect(db_path) as connection:  # MLflow stores every local root as an absolute path
        connection.execute("UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                           (relative, int(experiment_id)))
        # MLflow's built-in Default experiment (id 0) cannot be deleted; keep its root relative as well.
        connection.execute("UPDATE experiments SET artifact_location = 'mlruns/0' WHERE experiment_id = 0")
    client.set_experiment_tag(experiment_id, "mlflow.note.content", note)
    for key, value in tags.items():
        client.set_experiment_tag(experiment_id, key, value)
    return experiment_id


def find_run(client: Any, experiment_id: str, run_name: str, digest: str) -> str | None:
    runs = client.search_runs([experiment_id], filter_string=f"tags.source_digest = '{digest}'", max_results=50)
    for run in runs:
        if run.info.run_name == run_name and run.info.status == "FINISHED":
            return run.info.run_id
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_snapshot(paths: list[Path], folder: Path) -> tuple[Path, str]:
    """Copy the code files (relative to the repository root) into folder/code with a SHA-256 manifest."""
    target = folder / "code"
    manifest = {}
    for path in sorted(set(paths)):
        relative = path.resolve().relative_to(REPOSITORY_ROOT)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest[relative.as_posix()] = sha256_file(path)
    combined = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (target / "MANIFEST.json").write_text(json.dumps({"code_sha256": combined, "files": manifest}, indent=2))
    return target, combined


class RunLogger:
    """Log finished runs with their original times; artifacts go next to the database (relative root)."""

    def __init__(self, db_path: Path, *, relog: bool = False) -> None:
        self.mlflow, MlflowClient, self.Metric, self.Param, self.RunTag = load_mlflow()
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uri = f"sqlite:///{self.db_path.as_posix()}"
        self.client = MlflowClient(tracking_uri=self.uri)
        self.relog = relog
        self.logged: list[dict] = []

    def log(self, experiment_id: str, *, name: str, start_ms: int, end_ms: int, params: dict, metrics: dict,
            series: dict | None = None, tags: dict, artifacts: list, digest_inputs: Any, parent: str | None = None,
            status: str = "FINISHED") -> str:
        # Identity = the result files (not the code), so editing a module does not duplicate runs.
        digest = hashlib.sha256(json.dumps({"logger": LOGGER_VERSION, "name": name, "inputs": digest_inputs},
                                           sort_keys=True, default=str).encode()).hexdigest()
        existing = None if self.relog else find_run(self.client, experiment_id, name, digest)
        if existing:
            self.logged.append({"run_name": name, "run_id": existing, "status": "ALREADY LOGGED"})
            return existing
        all_tags = {"mlflow.user": SOURCE_USER, "source_digest": digest, "logged_by": "sdpo_dna.log_results",
                    "logged_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **tags}
        if parent:
            all_tags["mlflow.parentRunId"] = parent
        run = self.client.create_run(experiment_id, start_time=start_ms, tags={k: str(v) for k, v in all_tags.items()},
                                     run_name=name)
        run_id = run.info.run_id
        try:
            param_items = [self.Param(k, str(v)) for k, v in params.items() if v is not None]
            for start in range(0, len(param_items), 100):
                self.client.log_batch(run_id, params=param_items[start:start + 100], synchronous=True)
            points = [self.Metric(k, float(v), end_ms, 0) for k, v in metrics.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)]
            for key, values in (series or {}).items():
                points += [self.Metric(key, float(value), timestamp, int(step)) for step, value, timestamp in values]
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


# ---------------------------------------------------------------- inputs


def load_module_from_file(name: str, path: Path) -> Any:
    """Load a stdlib-only module without importing its package (sdpo_dna.jax_sdpo imports JAX on import)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def paper_table() -> dict:
    """PAPER_TABLE_1 as written in sdpo_dna/jax_sdpo/metrics.py, read without importing JAX."""
    tree = ast.parse((PACKAGE_DIR / "jax_sdpo" / "metrics.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PAPER_TABLE_1" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("PAPER_TABLE_1 not found in jax_sdpo/metrics.py")


def tar_mtimes(archive: Path) -> dict[str, float]:
    with tarfile.open(archive) as tar:
        return {member.name: member.mtime for member in tar.getmembers() if member.isfile()}


STEP_LINE = re.compile(r"epoch (\d+) \| step ([\d,]+)/([\d,]+) \| loss ([\d.]+) \| grad norm ([\d.]+) \| ([\d.]+) steps/s")
STAGE_LINE = re.compile(r"^Stage (\d): beta=([\d.e-]+), N=(\d+), epochs=(\d+), lr=([\d.e-]+)$")
STEPS_LINE = re.compile(r"^([\d,]+) sequences -> ([\d,]+) steps per epoch, ([\d,]+) steps in total$")
DONE_LINE = re.compile(r"^Stage (\d) done in ([\d.]+) minutes\. Weights saved to .*/runs/seed(\d+)/stage(\d)/final_params\.pkl$")
TABLE_HEAD = re.compile(r"^=== (pretrained|stage\d) \((\d+) sequences\) ===$")
TABLE_ROW = re.compile(r"^(\w+)\s+(-?[\d.]+|not run)\s+(-?[\d.]+)$")
SAVED_LINE = re.compile(r"^Saved metrics and sequences to .*/runs/seed(\d+)/(pretrained|stage\d)$")
LABELED_LINE = re.compile(r"^Saved ([\d,]+) labeled sequences to .*/runs/seed(\d+)/stage(\d)/labeled_data\.csv$")
HEADER_LINE = re.compile(r"^===== (python .*) =====$")


def parse_colab_log(text: str) -> dict:
    """Split the Colab job log into per-(seed, checkpoint) records: command, training config and curve, tables."""
    records: dict[tuple[int, str], dict] = {}
    facts: dict[str, Any] = {}
    command = None
    pending_train: dict | None = None
    pending_table: dict | None = None
    final_table: dict | None = None

    def record(seed: int, checkpoint: str) -> dict:
        return records.setdefault((seed, checkpoint), {"log": [], "train": None, "table": None, "command": None})

    buffer: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if match := HEADER_LINE.match(line):
            command = match.group(1)
            buffer = [raw]
            continue
        buffer.append(raw)
        if line.startswith("Devices:"):
            facts["device"] = line.split(":", 1)[1].strip()
        elif line.startswith("Loaded ") and "sequences of length" in line:
            numbers = re.findall(r"[\d,]+", line)
            facts["train_rows"], facts["sequence_length"] = int(numbers[0].replace(",", "")), int(numbers[1])
        elif line.startswith("Top 0.1% reference set:"):
            facts["top_reference_sequences"] = int(re.findall(r"\d+", line.split(":")[1])[0])
        elif match := LABELED_LINE.match(line):
            rec = record(int(match.group(2)), f"stage{match.group(3)}")
            rec["relabeled_samples"] = int(match.group(1).replace(",", ""))
        elif match := STAGE_LINE.match(line):
            pending_train = {"stage": int(match.group(1)), "beta": float(match.group(2)), "batch_size": int(match.group(3)),
                             "epochs": int(match.group(4)), "learning_rate": float(match.group(5)), "curve": [],
                             "epochs_finished": 0, "command": command}
        elif pending_train is not None and (match := STEPS_LINE.match(line)):
            pending_train.update(train_sequences=int(match.group(1).replace(",", "")),
                                 steps_per_epoch=int(match.group(2).replace(",", "")),
                                 total_steps=int(match.group(3).replace(",", "")))
        elif pending_train is not None and (match := STEP_LINE.search(line)):
            pending_train["curve"].append({"epoch": int(match.group(1)), "step": int(match.group(2).replace(",", "")),
                                           "loss": float(match.group(4)), "grad_norm": float(match.group(5)),
                                           "steps_per_second": float(match.group(6))})
        elif pending_train is not None and line.startswith("finished epoch"):
            pending_train["epochs_finished"] += 1
        elif match := DONE_LINE.match(line):
            seed = int(match.group(3))
            pending_train["minutes"] = float(match.group(2))
            rec = record(seed, f"stage{match.group(4)}")
            rec["train"], rec["command"] = pending_train, command
            pending_train = None
        elif match := TABLE_HEAD.match(line):
            pending_table = {"name": match.group(1), "rows": {}, "num_sequences": int(match.group(2))}
        elif line.startswith("=== Final SDPO model, mean over seeds"):
            final_table = {"rows": {}}
        elif final_table is not None and (match := re.match(r"^(\w+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+\+/- ([\d.]+)$", line)):
            final_table["rows"][match.group(1)] = (float(match.group(2)), float(match.group(4)))
        elif pending_table is not None and (match := TABLE_ROW.match(line)):
            value = None if match.group(2) == "not run" else float(match.group(2))
            pending_table["rows"][match.group(1)] = (value, float(match.group(3)))
        elif match := SAVED_LINE.match(line):
            seed, checkpoint = int(match.group(1)), match.group(2)
            rec = record(seed, checkpoint)
            rec["table"] = pending_table
            rec["command"] = rec["command"] or command
            rec["log"] = list(buffer)
            buffer = []
            pending_table = None
    facts["final_table"] = final_table
    return {"records": records, "facts": facts}


def check_close(label: str, logged: float, printed: float, places: int = 3) -> None:
    if round(logged, places) != round(printed, places) and abs(logged - printed) > 0.5 * 10 ** -places + 1e-12:
        raise ValueError(f"{label}: metrics JSON {logged} does not match the Colab log {printed}")


# ---------------------------------------------------------------- the DNA results


def script_for(command: str | None) -> Path:
    if command and "06_run_more_seeds_and_average.py" in command:
        return PACKAGE_DIR / "scripts" / "06_run_more_seeds_and_average.py"
    if command and "03_evaluate.py" in command:
        return PACKAGE_DIR / "scripts" / "03_evaluate.py"
    return PACKAGE_DIR / "scripts" / "04_train_stage.py"


def log_dna_results(db_path: Path = DEFAULT_DB, results_dir: Path = RESULTS_DIR, *, relog: bool = False) -> list[dict]:
    logger = RunLogger(db_path, relog=relog)
    client = logger.client
    experiment_id = ensure_experiment(client, logger.db_path, EXPERIMENT, EXPERIMENT_NOTE, {
        "track": "dna", "paper": "arXiv:2507.04832 (ICLR 2026) Table 1, row SDPO",
        # MLflow 3 opens an experiment in its GenAI (traces) view unless it is marked as model development.
        "mlflow.experimentKind": "custom_model_development",
        "code": "sdpo_dna (jax_sdpo, colab, scripts, notebooks)", "store_layout": "artifacts in mlruns/artifacts/sdpo_dna next to mlflow.db",
    })
    runs_dir = results_dir / "runs"
    log_path = results_dir / "colab_jobs" / "log.txt"
    parsed = parse_colab_log(log_path.read_text(encoding="utf-8"))
    records, facts = parsed["records"], parsed["facts"]
    mtimes = tar_mtimes(results_dir / "sdpo_results.tar.gz")
    paper = paper_table()
    config_module = load_module_from_file("sdpo_dna_jax_config", PACKAGE_DIR / "jax_sdpo" / "config.py")
    jax_code = sorted((PACKAGE_DIR / "jax_sdpo").glob("*.py"))
    common_code = [PACKAGE_DIR / "scripts" / "_common.py", Path(__file__).resolve()]
    summary_path = runs_dir / "average_seeds_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_seed_summary(summary)
    seed_parent_ids: dict[int, str] = {}

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for seed in summary["seeds"]:
            seed_dir = runs_dir / f"seed{seed}"
            checkpoints = ["pretrained", "stage1", "stage2", "stage3"]
            times = {}
            for checkpoint in checkpoints:
                names = [n for n in mtimes if n.startswith(f"runs/seed{seed}/{checkpoint}/")]
                start_name = f"runs/seed{seed}/{checkpoint}/stage_config.json"
                end_name = f"runs/seed{seed}/{checkpoint}/{checkpoint}_metrics.json"
                times[checkpoint] = (ms(mtimes.get(start_name, min(mtimes[n] for n in names))), ms(mtimes[end_name]))
            config = config_module.make_config("/content/drive/MyDrive/sdpo_runs", seed=seed)
            config_params = {f"config.{group}.{key}": value
                             for group in ("model", "diffusion", "train", "eval")
                             for key, value in asdict(getattr(config, group)).items()}
            config_params["config.oracle_backend"] = config.oracle_backend
            stage3 = json.loads((seed_dir / "stage3" / "stage3_metrics.json").read_text())
            train_minutes = sum((records.get((seed, f"stage{k}"), {}).get("train") or {}).get("minutes", 0) for k in (1, 2, 3))
            parent_dir = scratch / f"seed{seed}-parent"
            parent_dir.mkdir()
            code_dir, code_sha = code_snapshot([PACKAGE_DIR / "scripts" / "colab_run.py",
                                                PACKAGE_DIR / "notebooks" / "sdpo_jax_colab_tpu.ipynb",
                                                PACKAGE_DIR / "scripts" / "05_run_paper_pipeline.py",
                                                PACKAGE_DIR / "scripts" / "06_run_more_seeds_and_average.py",
                                                PACKAGE_DIR / "jax_sdpo" / "config.py", *common_code], parent_dir)
            parent_metrics = {f"final_{k}": stage3[k] for k in EVAL_METRICS if stage3.get(k) is not None}
            parent_metrics.update({f"final_{k}_delta_vs_paper": stage3[k] - v for k, v in SDPO_PAPER_DNA.items()})
            parent_metrics["train_minutes_total"] = round(train_minutes, 2)
            parent_id = logger.log(
                experiment_id, name=f"jax-tpu-seed{seed}", start_ms=times["pretrained"][0], end_ms=times["stage3"][1],
                params={"seed": seed, "device": facts.get("device"), "train_rows": facts.get("train_rows"),
                        "sequence_length": facts.get("sequence_length"),
                        "top_reference_sequences": facts.get("top_reference_sequences"),
                        "stages": "pretrained,stage1,stage2,stage3", "drive_root": "/content/drive/MyDrive/sdpo_runs",
                        **config_params},
                metrics=parent_metrics,
                tags={"family": "pipeline", "seed": seed, "track": "dna", "implementation": "jax_sdpo (JAX port)",
                      "device": facts.get("device"), "code_sha256": code_sha,
                      "mlflow.source.name": "sdpo_dna/scripts/colab_run.py", "mlflow.source.type": "LOCAL",
                      "driver_notebook": "sdpo_dna/notebooks/sdpo_jax_colab_tpu.ipynb",
                      "timestamps_source": "Colab file mtimes in sdpo_results.tar.gz (UTC)",
                      "mlflow.note.content": f"Seed {seed}: pretrained evaluation, then SDPO stages 1-3 "
                                             f"(paper Table 5). Final stage-3 metrics are on this run; each "
                                             f"checkpoint is a nested run."},
                artifacts=[(code_dir, "code")],
                digest_inputs={"seed": seed, "stage3": sha256_file(seed_dir / "stage3" / "stage3_metrics.json")},
            )
            seed_parent_ids[seed] = parent_id
            for checkpoint in checkpoints:
                folder = seed_dir / checkpoint
                metrics_file, sequences_file = folder / f"{checkpoint}_metrics.json", folder / f"{checkpoint}_sequences.txt"
                result = json.loads(metrics_file.read_text())
                sequences = [line.strip() for line in sequences_file.read_text().splitlines() if line.strip()]
                if len(sequences) != result["num_sequences"]:
                    raise ValueError(f"{sequences_file}: {len(sequences)} sequences, metrics say {result['num_sequences']}")
                rec = records.get((seed, checkpoint))
                if rec is None or rec["table"] is None:
                    raise ValueError(f"no evaluation table for seed {seed} {checkpoint} in the Colab log")
                for key, (printed, _paper) in rec["table"]["rows"].items():
                    if printed is None:
                        if result.get(key) is not None:
                            raise ValueError(f"seed {seed} {checkpoint}: {key} printed 'not run' but is {result[key]}")
                        continue
                    check_close(f"seed {seed} {checkpoint} {key}", result[key], printed)
                reference = paper["pretrained" if checkpoint == "pretrained" else "sdpo"]
                metrics = {k: result[k] for k in EVAL_METRICS if result.get(k) is not None}
                for key, value in reference.items():
                    metrics[f"paper_{key}"] = value
                    if result.get(key) is not None:
                        metrics[f"{key}_delta_vs_paper"] = result[key] - value
                work = scratch / f"seed{seed}-{checkpoint}"
                work.mkdir()
                diagnostics = diagnostics_report(sequences, rng=random.Random(seed))
                (work / "tier0_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
                metrics.update({"tier0_duplicate_rate": diagnostics["duplicate_rate"],
                                "tier0_max_pairwise_identity": diagnostics["max_pairwise_identity"],
                                "tier0_kmer6_entropy_bits": diagnostics["kmer_entropy_bits"]})
                (work / "colab_log_excerpt.txt").write_text("\n".join(rec["log"]) + "\n")
                script = script_for(rec["command"])
                code_dir, code_sha = code_snapshot([*jax_code, script, *common_code,
                                                    PACKAGE_DIR / "colab" / "improvements" / "diagnostics.py"], work)
                params = {"seed": seed, "checkpoint": checkpoint, "num_sequences": result["num_sequences"],
                          "sampling_steps": config.diffusion.sampling_steps,
                          "eval_num_sample_batches": config.eval.num_sample_batches,
                          "eval_samples_per_batch": config.eval.samples_per_batch,
                          "eval_likelihood_steps": config.eval.likelihood_steps,
                          "eval_atac_threshold": config.eval.atac_threshold,
                          "eval_top_quantile": config.eval.top_quantile,
                          "oracle_backend": config.oracle_backend}
                tags = {"family": "eval" if checkpoint == "pretrained" else "train", "seed": seed, "stage": checkpoint,
                        "track": "dna", "command": rec["command"], "code_sha256": code_sha,
                        "mlflow.source.name": script.relative_to(REPOSITORY_ROOT).as_posix(),
                        "mlflow.source.type": "LOCAL", "device": facts.get("device"),
                        "timestamps_source": "Colab file mtimes in sdpo_results.tar.gz (UTC)",
                        "tier0_source": "sdpo_dna.colab.improvements.diagnostics on the 640 attached sequences"}
                if result.get("jaspar_corr") is None:
                    tags["metrics_not_run"] = "jaspar_corr (needs gReLU, --jaspar)"
                artifacts = [(metrics_file, None), (sequences_file, None), (work / "tier0_diagnostics.json", None),
                             (work / "colab_log_excerpt.txt", None), (code_dir, "code")]
                series = {}
                if checkpoint != "pretrained":
                    stage_cfg = json.loads((folder / "stage_config.json").read_text())
                    train = rec.get("train")
                    if train is None:
                        raise ValueError(f"no training block for seed {seed} {checkpoint} in the Colab log")
                    for key in ("beta", "batch_size", "epochs", "learning_rate"):
                        if abs(float(train[key]) - float(stage_cfg[key])) > 1e-12:
                            raise ValueError(f"seed {seed} {checkpoint}: log {key}={train[key]} but stage_config {stage_cfg[key]}")
                    params.update({f"stage.{k}": v for k, v in stage_cfg.items()})
                    params.update({"train_sequences": train.get("train_sequences"), "steps_per_epoch": train.get("steps_per_epoch"),
                                   "total_steps": train.get("total_steps"),
                                   "reference_model": "pretrained (frozen)",
                                   "initial_weights": "pretrained" if checkpoint == "stage1" else f"stage{int(checkpoint[-1]) - 1}",
                                   "train_data": "gosai_all.csv" if checkpoint == "stage1" else "labeled_data.csv (relabeled by the finetune oracle)"})
                    params.update({f"config.train.{k}": v for k, v in asdict(config.train).items()})
                    metrics["train_minutes"] = train["minutes"]
                    metrics["train_epochs_finished"] = train["epochs_finished"]
                    if rec.get("relabeled_samples"):
                        metrics["relabeled_samples"] = rec["relabeled_samples"]
                    curve = train["curve"]
                    if curve:
                        # The log prints the running average steps/s since training began (right after
                        # stage_config.json is written), so a point's wall time is start + step / (steps/s).
                        start_ms = times[checkpoint][0]
                        stamps = [start_ms + int(1000 * p["step"] / p["steps_per_second"]) for p in curve]
                        series = {name: [(p["step"], p[field], stamp) for p, stamp in zip(curve, stamps)]
                                  for name, field in (("train_loss", "loss"), ("train_grad_norm", "grad_norm"),
                                                      ("train_steps_per_second", "steps_per_second"),
                                                      ("train_epoch", "epoch"))}
                        metrics["train_loss_first_logged"] = curve[0]["loss"]
                        metrics["train_loss_last_logged"] = curve[-1]["loss"]
                        metrics["train_loss_mean_last_10_logged"] = sum(p["loss"] for p in curve[-10:]) / len(curve[-10:])
                        metrics["train_logged_points"] = len(curve)
                        tags["curve_note"] = "loss logged every 1,000 steps (TrainConfig.log_every_steps); stages 2-3 have fewer steps than that"
                    artifacts.insert(0, (folder / "stage_config.json", None))
                logger.log(experiment_id, name=f"seed{seed}-{checkpoint}", start_ms=times[checkpoint][0],
                           end_ms=times[checkpoint][1], params=params, metrics=metrics, series=series, tags=tags,
                           artifacts=artifacts, parent=parent_id,
                           digest_inputs={"metrics": sha256_file(metrics_file), "sequences": sha256_file(sequences_file)})

        # The 3-seed summary: the create_mlflow_run.py contract of sdpo_dna.colab.tracking, as the reference run.
        per_seed = {seed: json.loads((runs_dir / f"seed{seed}" / "stage3" / "stage3_metrics.json").read_text())
                    for seed in summary["seeds"]}
        for name, values in summary["metrics"].items():
            for seed, value in values["per_seed"].items():
                if value != per_seed[int(seed)][name]:
                    raise ValueError(f"summary {name} seed {seed}: {value} != stage3_metrics.json {per_seed[int(seed)][name]}")
        final_rows = (facts.get("final_table") or {}).get("rows", {})
        for name, (mean, spread) in final_rows.items():
            check_close(f"summary {name} mean", summary["metrics"][name]["mean"], mean)
            check_close(f"summary {name} std", summary["metrics"][name]["std"], spread)
        record = seed_summary_record(summary, summary_path.name, now=REFERENCE_SUMMARY_RUN["created_utc"])
        record["params"]["python_version"] = REFERENCE_SUMMARY_RUN["python_version"]
        work = scratch / "summary"
        work.mkdir()
        code_dir, code_sha = code_snapshot([PACKAGE_DIR / "colab" / "tracking.py",
                                            PACKAGE_DIR / "scripts" / "06_run_more_seeds_and_average.py",
                                            Path(__file__).resolve()], work)
        series = {name: [(step, value, REFERENCE_SUMMARY_RUN["start_ms"]) for step, value in points]
                  for name, points in record["metric_series"].items()}
        logger.log(experiment_id, name=record["run_name"], start_ms=REFERENCE_SUMMARY_RUN["start_ms"],
                   end_ms=REFERENCE_SUMMARY_RUN["end_ms"], params=record["params"], metrics=record["metrics"],
                   series=series,
                   tags={**record["tags"], "family": "summary", "track": "dna", "code_sha256": code_sha,
                         "mlflow.source.name": REFERENCE_SUMMARY_RUN["source"], "mlflow.source.type": "LOCAL",
                         "carried_over_from": f"reference mlflow.db, experiment 'SDPO', run {REFERENCE_SUMMARY_RUN['run_id']}",
                         "record_code": "sdpo_dna.colab.tracking.seed_summary_record",
                         "seed_runs": ",".join(f"{s}:{rid}" for s, rid in sorted(seed_parent_ids.items()))},
                   artifacts=[(summary_path, None), (code_dir, "code")],
                   digest_inputs={"summary": sha256_file(summary_path)})
    return logger.logged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite store (artifacts go to mlruns/ next to it)")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="the downloaded colab_results folder")
    parser.add_argument("--relog", action="store_true", help="log again even when the same inputs are already logged")
    args = parser.parse_args(argv)
    for entry in log_dna_results(args.db, args.results, relog=args.relog):
        print(f"{entry['status']:<15} {entry['run_name']:<24} {entry['run_id']}")


if __name__ == "__main__":
    main()

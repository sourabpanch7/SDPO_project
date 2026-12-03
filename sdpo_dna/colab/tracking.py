"""BL-011 / BL-012 MLflow experiment tracking: store setup, run records, and the seed-averaged summary run (notebook cell 27).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from .config import (
    _reject_constant, ConfigError, ENV_TRACKING_URI, ResolvedConfig, sanitize_uri, sanitize_value,
    UPSTREAM_PINNED_SHA,
)
from .data_assets import ASSET_STAGE


TRACKING_STAGE = "tracking"
MLFLOW_REQUIREMENT = "mlflow>=3.0,!=3.17.0"
TRACKING_ARTIFACT_DIR_NAME = "artifacts"
TRACKING_SOURCE_NAME = "sdpo_dna_colab_execution.ipynb"
SETUP_FAMILY = "setup"
SETUP_METHOD = "runtime"
SEED_SUMMARY_FILE_NAME = "average_seeds_summary.json"
SEED_SUMMARY_TAGS = {
    "dataset": "dna",
    "experiment_family": "seed_average_summary",
    "aggregation": "mean_std_over_seeds",
}
SEED_SUMMARY_FIELDS = ("mean", "std", "per_seed", "paper")
SEED_SUMMARY_TOLERANCE = 1e-9
SEED_SUMMARY_RELOG = False
# Reported SDPO numbers for the DNA task, as recorded in average_seeds_summary.json.
SDPO_PAPER_DNA = {
    "pred_activity_median": 6.3,
    "atac_acc_percent": 94.8,
    "kmer3_corr": 0.9,
    "app_log_lik_median": -246,
}
METRIC_NAME_PATTERN = re.compile(r"[A-Za-z0-9_]{1,200}")
WINDOWS_DRIVE_PATTERN = re.compile(r"^/?[A-Za-z]:[/\\]")


class TrackingError(Exception):
    """MLflow setup, validation, or logging failed. The reason names the step."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason


@dataclass(frozen=True)
class TrackingSession:
    """Where runs go. Built once by setup_tracking and passed to every logger call."""

    tracking_uri: str
    uri_source: str
    experiment_name: str
    experiment_id: str
    artifact_location: str
    artifacts_enabled: bool
    artifact_note: str
    mlflow_version: str
    # The folder a relative artifact root resolves against (the SQLite store's folder); None for absolute roots.
    artifact_base: str | None = None
    # Log the sdpo_dna.colab code and the notebooks with every run (the live setup cell turns it on).
    log_code: bool = False


def load_mlflow() -> Any:
    try:
        import mlflow
    except ImportError as exc:
        raise TrackingError("mlflow_missing", f"install {MLFLOW_REQUIREMENT} in the dependency cell") from exc
    return mlflow


def tracking_uri_for(config: ResolvedConfig, environ: Mapping[str, str] | None = None) -> tuple[str, str]:
    """MLFLOW_TRACKING_URI wins when set; otherwise the SQLite store under BASE_PATH, as create_mlflow_run.py builds it."""
    environ = os.environ if environ is None else environ
    if environ.get(ENV_TRACKING_URI):
        return environ[ENV_TRACKING_URI], f"env:{ENV_TRACKING_URI}"
    return f"sqlite:///{config.tracking_store_path.as_posix()}", "config"


def point_mlflow_at(mlflow: Any, uri: str) -> None:
    """Set the in-process tracking URI. mlflow.set_tracking_uri also exports MLFLOW_TRACKING_URI; undo that so
    only a user-set variable ever reads as an override (otherwise a check's temporary store would leak)."""
    previous = os.environ.get(ENV_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if previous is None:
        os.environ.pop(ENV_TRACKING_URI, None)
    else:
        os.environ[ENV_TRACKING_URI] = previous


def foreign_artifact_root(location: str | None, os_name: str = os.name) -> str | None:
    """Explain why a local artifact root belongs to another operating system, or return None."""
    if not location:
        return None
    parts = urlsplit(location)
    scheme = parts.scheme.lower()
    if len(scheme) == 1:  # a bare drive path such as C:\runs parses with scheme 'c'
        path = location
    elif scheme in ("", "file"):
        path = parts.path
    else:
        return None  # remote stores (s3, gs, mlflow-artifacts, ...) are not local paths
    windows_form = WINDOWS_DRIVE_PATTERN.match(path) is not None
    if windows_form and os_name != "nt":
        return "the experiment's artifact root is a Windows path and this runtime is not Windows"
    if not windows_form and os_name == "nt" and path.startswith("/"):
        return "the experiment's artifact root is a POSIX path and this runtime is Windows"
    return None


def setup_tracking(
    config: ResolvedConfig, *, environ: Mapping[str, str] | None = None, mlflow_module: Any = None,
    log_code: bool = False,
) -> TrackingSession:
    """BL-011: point MLflow at the configured store and get or create the experiment. Safe to call again."""
    experiment_name = config.experiment_name  # raises DecisionUnresolvedError before any store is touched
    mlflow = mlflow_module or load_mlflow()
    uri, uri_source = tracking_uri_for(config, environ)
    artifact_root = None
    if uri_source == "config":
        config.tracking_store_path.parent.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", experiment_name)
        artifact_root = (config.tracking_store_path.parent / TRACKING_ARTIFACT_DIR_NAME / slug).resolve().as_uri()
    point_mlflow_at(mlflow, uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(experiment_name, artifact_location=artifact_root)
        experiment = client.get_experiment_by_name(experiment_name)
    if experiment.lifecycle_stage != "active":
        raise TrackingError(
            "experiment_deleted", f"experiment '{experiment_name}' is deleted; restore it or set another name"
        )
    problem = foreign_artifact_root(experiment.artifact_location)
    return TrackingSession(
        tracking_uri=uri,
        uri_source=uri_source,
        experiment_name=experiment_name,
        experiment_id=experiment.experiment_id,
        artifact_location=experiment.artifact_location,
        artifacts_enabled=problem is None,
        artifact_note="" if problem is None else f"{problem}; artifacts are skipped, metrics are still logged",
        mlflow_version=mlflow.__version__,
        artifact_base=relative_artifact_base(
            experiment.artifact_location, uri[len("sqlite:///"):] if uri.startswith("sqlite:///") else None
        ),
        log_code=log_code,
    )


def display_tracking_uri(session: TrackingSession) -> str:
    """The configured SQLite URI holds no credentials and sanitize_uri would drop a Windows drive; sanitize others."""
    return session.tracking_uri if session.uri_source == "config" else sanitize_uri(session.tracking_uri)


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, Mapping):
        for name, item in value.items():
            _flatten(f"{prefix}.{name}" if prefix else str(name), item, out)
    else:
        out[prefix] = value
    return out


def config_params(config: ResolvedConfig) -> dict[str, str]:
    """The effective configuration as dotted MLflow parameters, for example config.training.beta."""
    flat = _flatten("config", sanitize_value(config.effective_dict()), {})
    params = {name: ",".join(map(str, value)) if isinstance(value, list) else str(value) for name, value in flat.items()}
    params["config.base_path_source"] = config.base_path_source
    params["config.override_sources"] = ",".join(config.override_sources)
    return params


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _artifact_entries(artifact_paths: Any) -> list[tuple[Path, str | None]]:
    """Accept paths or (path, artifact_dir) pairs."""
    entries = []
    for item in artifact_paths or ():
        path, folder = item if isinstance(item, tuple) else (item, None)
        entries.append((Path(path), folder))
    return entries


def log_tracking_record(
    record: Mapping[str, Any],
    artifact_paths: Any = (),
    *,
    session: TrackingSession,
    config: ResolvedConfig | None = None,
    ledger: list | None = None,
    mlflow_module: Any = None,
) -> str:
    """BL-012: log one run record and its artifacts, end the run with its status, and return the run id.

    The record holds run_name, tags, params, metrics, and optionally metric_series ({name: [(step, value)]}),
    context (logged as context.json), run_status, and include_config (default True: add config.* parameters).
    """
    mlflow = mlflow_module or load_mlflow()
    if mlflow.get_tracking_uri() != session.tracking_uri:
        point_mlflow_at(mlflow, session.tracking_uri)
    record_tags = {name: str(value) for name, value in (record.get("tags") or {}).items() if value is not None}
    tags = {"mlflow.source.name": TRACKING_SOURCE_NAME, "mlflow.source.type": "NOTEBOOK", **record_tags}
    params = {name: value for name, value in (record.get("params") or {}).items() if value is not None}
    if config is not None and record.get("include_config", True):
        params.update(config_params(config))
    metrics, skipped = {}, []
    for name, value in (record.get("metrics") or {}).items():
        number = _finite_number(value)
        if number is None:
            skipped.append(name)
        else:
            metrics[name] = number
    series = {name: list(points) for name, points in (record.get("metric_series") or {}).items()}
    entries = _artifact_entries(artifact_paths)
    missing = [path.name for path, _folder in entries if not path.is_file()]
    run_status = record.get("run_status") or (
        "FAILED" if str(record_tags.get("status", "")).lower() in ("fail", "failed") else "FINISHED"
    )

    stale = mlflow.active_run()
    if stale is not None:
        print(f"NOTE: ending run {stale.info.run_id} that an interrupted cell left active")
        mlflow.end_run(status="KILLED")
    run = mlflow.start_run(run_name=record["run_name"], experiment_id=session.experiment_id, tags=tags)
    final_status = "FAILED"
    try:
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        for name, points in series.items():
            for step, value in points:
                number = _finite_number(value)
                if number is None:
                    raise TrackingError("metric_invalid", f"{name} at step {step} is not a finite number")
                mlflow.log_metric(name, number, step=int(step))
        if session.artifacts_enabled:
            for path, folder in entries:
                if path.is_file():
                    log_run_artifact(mlflow, session, run.info, path, folder)
            if record.get("context"):
                log_run_dict(mlflow, session, run.info, sanitize_value(dict(record["context"])), "context.json")
            if config is not None and record.get("include_config", True):
                log_run_dict(mlflow, session, run.info, sanitize_value(config.effective_dict()), "config/effective_config.json")
            if session.log_code and record.get("include_code", True):
                log_code_snapshot(mlflow, session, run.info)
        else:
            mlflow.set_tag("artifacts_skipped", session.artifact_note[:500])
        if missing:
            mlflow.set_tag("artifacts_missing", ",".join(missing)[:500])
        if skipped:
            mlflow.set_tag("metrics_skipped", ",".join(skipped)[:500])
        final_status = run_status
    finally:
        mlflow.end_run(status=final_status)
    if ledger is not None:
        ledger.append(
            {"run_name": record["run_name"], "run_id": run.info.run_id, "status": final_status,
             "kind": record_tags.get("family") or record_tags.get("experiment_family") or "run"}
        )
    return run.info.run_id


# ---- Relative artifact roots (a portable store) ----
# MLflow resolves a relative artifact root against the working directory. The shipped mlflow.db keeps relative
# roots (mlruns/artifacts/<experiment>) so it opens on any machine; artifacts of such an experiment are written next
# to the database instead, which is also where `mlflow ui` started in that folder looks for them.


def relative_artifact_base(location: str | None, store_file: Path | str | None) -> str | None:
    """The folder a relative artifact root is resolved against (the store's folder), or None for absolute roots."""
    if not location or store_file is None:
        return None
    if urlsplit(location).scheme or WINDOWS_DRIVE_PATTERN.match(location) or PurePosixPath(location).is_absolute():
        return None
    return str(Path(store_file).resolve().parent)


def _is_relative_uri(uri: str) -> bool:
    return not (urlsplit(uri).scheme or WINDOWS_DRIVE_PATTERN.match(uri) or PurePosixPath(uri).is_absolute())


def _run_repository(session: Any, run_info: Any) -> Any:
    from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository

    return LocalArtifactRepository(str(Path(session.artifact_base) / run_info.artifact_uri))


def log_run_artifact(mlflow: Any, session: Any, run_info: Any, path: Path | str, folder: str | None = None) -> None:
    """mlflow.log_artifact for the active run, or a write next to the store when the run's root is relative."""
    if getattr(session, "artifact_base", None) is None or not _is_relative_uri(run_info.artifact_uri):
        mlflow.log_artifact(str(path), artifact_path=folder)
    else:
        _run_repository(session, run_info).log_artifact(str(path), folder)


def log_run_artifacts(mlflow: Any, session: Any, run_info: Any, path: Path | str, folder: str | None = None) -> None:
    """mlflow.log_artifacts (a folder) with the same relative-root rule as log_run_artifact."""
    if getattr(session, "artifact_base", None) is None or not _is_relative_uri(run_info.artifact_uri):
        mlflow.log_artifacts(str(path), artifact_path=folder)
    else:
        _run_repository(session, run_info).log_artifacts(str(path), folder)


def log_run_dict(mlflow: Any, session: Any, run_info: Any, data: Any, artifact_file: str) -> None:
    """mlflow.log_dict with the same relative-root rule as log_run_artifact."""
    if getattr(session, "artifact_base", None) is None or not _is_relative_uri(run_info.artifact_uri):
        mlflow.log_dict(data, artifact_file)
        return
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder, PurePosixPath(artifact_file).name)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        parent = str(PurePosixPath(artifact_file).parent)
        _run_repository(session, run_info).log_artifact(str(target), None if parent == "." else parent)


# ---- Code snapshot: a notebook run carries the modular code that produced it ----


def code_snapshot_entries() -> list[tuple[Path, str]]:
    """(file, artifact folder) for this package's notebook library and the notebooks that import it."""
    library = Path(__file__).resolve().parent  # <module>/colab
    module_dir = library.parent  # sdpo_dna/ or sdpo_code/
    root = module_dir.parent  # the repository root
    files = sorted(path for path in library.rglob("*.py") if "__pycache__" not in path.parts)
    files += sorted((module_dir / "notebooks").glob("*.ipynb"))
    return [(path, "code/" + path.parent.relative_to(root).as_posix()) for path in files]


def code_snapshot_manifest(entries: list[tuple[Path, str]]) -> dict[str, Any]:
    files = {f"{folder}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path, folder in entries}
    return {"code_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def log_code_snapshot(mlflow: Any, session: Any, run_info: Any) -> str:
    """Log the library and notebook files under code/ with a SHA-256 manifest; tag the run with code_sha256."""
    entries = code_snapshot_entries()
    manifest = code_snapshot_manifest(entries)
    for path, folder in entries:
        log_run_artifact(mlflow, session, run_info, path, folder)
    log_run_dict(mlflow, session, run_info, manifest, "code/MANIFEST.json")
    mlflow.set_tag("code_sha256", manifest["code_sha256"])
    return manifest["code_sha256"]


# ---- Seed-averaged summary (the create_mlflow_run.py contract) ----


def summarize_seed_metrics(
    per_seed: Mapping[int, Mapping[str, float]], paper: Mapping[str, float] = SDPO_PAPER_DNA
) -> dict[str, Any]:
    """Build average_seeds_summary.json from per-seed results: mean and population std (ddof 0) per metric."""
    if not per_seed:
        raise TrackingError("summary_invalid", "no seed results to summarize")
    seeds = sorted(per_seed)
    metrics = {}
    for name, paper_value in paper.items():
        values = {seed: per_seed[seed][name] for seed in seeds if name in per_seed[seed]}
        if len(values) != len(seeds):
            raise TrackingError("summary_invalid", f"metric '{name}' is missing for some seeds")
        numbers = list(values.values())
        metrics[name] = {
            "mean": statistics.fmean(numbers),
            "std": statistics.pstdev(numbers),
            "per_seed": {str(seed): value for seed, value in values.items()},
            "paper": paper_value,
        }
    return {"seeds": seeds, "metrics": metrics}


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= SEED_SUMMARY_TOLERANCE * max(1.0, abs(left), abs(right))


def validate_seed_summary(summary: Any) -> None:
    """Reject a summary whose shape, numbers, or mean and std disagree with its per-seed values."""
    if not isinstance(summary, Mapping) or set(summary) < {"seeds", "metrics"}:
        raise TrackingError("summary_invalid", "expected an object with 'seeds' and 'metrics'")
    seeds, metrics = summary["seeds"], summary["metrics"]
    if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise TrackingError("summary_invalid", "'seeds' must be a non-empty list of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise TrackingError("summary_invalid", "'seeds' has duplicates")
    if not isinstance(metrics, Mapping) or not metrics:
        raise TrackingError("summary_invalid", "'metrics' must be a non-empty object")
    seed_keys = {str(seed) for seed in seeds}
    for name, values in metrics.items():
        if not isinstance(name, str) or METRIC_NAME_PATTERN.fullmatch(name) is None:
            raise TrackingError("summary_invalid", f"metric name {name!r} is not a valid MLflow key")
        if not isinstance(values, Mapping) or set(values) < set(SEED_SUMMARY_FIELDS):
            raise TrackingError("summary_invalid", f"'{name}' needs {list(SEED_SUMMARY_FIELDS)}")
        per_seed = values["per_seed"]
        if not isinstance(per_seed, Mapping) or set(per_seed) != seed_keys:
            raise TrackingError("summary_invalid", f"'{name}.per_seed' keys must be exactly the seeds {sorted(seed_keys)}")
        numbers = {field_name: _finite_number(values[field_name]) for field_name in ("mean", "std", "paper")}
        numbers.update({f"per_seed.{seed}": _finite_number(value) for seed, value in per_seed.items()})
        bad = [field_name for field_name, number in numbers.items() if number is None]
        if bad:
            raise TrackingError("summary_invalid", f"'{name}' has non-finite or non-numeric {bad}")
        observed = [float(value) for value in per_seed.values()]
        if not _close(values["mean"], statistics.fmean(observed)) or not _close(values["std"], statistics.pstdev(observed)):
            raise TrackingError(
                "summary_inconsistent",
                f"'{name}' mean/std ({values['mean']}, {values['std']}) do not match its per-seed values",
            )


def summary_digest(summary: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(summary, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def seed_summary_record(
    summary: Mapping[str, Any], source_name: str = SEED_SUMMARY_FILE_NAME, *, now: datetime | None = None
) -> dict[str, Any]:
    """The run that create_mlflow_run.py logs: same run name pattern, params, tags, and metrics."""
    validate_seed_summary(summary)
    now = datetime.now(timezone.utc) if now is None else now
    seeds, metrics = summary["seeds"], summary["metrics"]
    scalars, series = {}, {}
    for name, values in metrics.items():
        scalars[f"{name}_mean"] = values["mean"]
        scalars[f"{name}_std"] = values["std"]
        scalars[f"{name}_paper"] = values["paper"]
        scalars[f"{name}_delta_vs_paper"] = values["mean"] - values["paper"]
        series[f"{name}_per_seed"] = [(int(seed), value) for seed, value in values["per_seed"].items()]
    return {
        "run_name": f"dna_{now.strftime('%d%m%Y%H%M%S')}",
        "tags": {**SEED_SUMMARY_TAGS, "run_timestamp_utc": now.isoformat(), "summary_sha256": summary_digest(summary)},
        "params": {
            "seeds": ",".join(str(seed) for seed in seeds),
            "n_seeds": len(seeds),
            "metric_names": ",".join(metrics),
            "source_file": source_name,
            "python_version": sys.version.split()[0],
        },
        "metrics": scalars,
        "metric_series": series,
        "include_config": False,
    }


def find_seed_summary(config: ResolvedConfig) -> Path | None:
    for folder in (config.path("outputs"), config.base_path):
        candidate = folder / SEED_SUMMARY_FILE_NAME
        if candidate.is_file():
            return candidate
    return None


def load_seed_summary(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, json.JSONDecodeError, ConfigError) as exc:
        raise TrackingError("summary_invalid", f"could not read {Path(path).name}: {exc}") from exc


def find_logged_summary(session: TrackingSession, digest: str, *, mlflow_module: Any = None) -> str | None:
    """Return the id of a finished run that already logged this exact summary, or None."""
    mlflow = mlflow_module or load_mlflow()
    runs = mlflow.MlflowClient(tracking_uri=session.tracking_uri).search_runs(
        [session.experiment_id],
        filter_string=f"tags.summary_sha256 = '{digest}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def log_seed_summary(
    path: Path,
    *,
    session: TrackingSession,
    ledger: list | None = None,
    relog: bool = False,
    now: datetime | None = None,
) -> tuple[str, bool]:
    """Validate and log one average_seeds_summary.json. Returns (run id, logged now)."""
    summary = load_seed_summary(path)
    record = seed_summary_record(summary, Path(path).name, now=now)
    existing = None if relog else find_logged_summary(session, record["tags"]["summary_sha256"])
    if existing is not None:
        return existing, False
    run_id = log_tracking_record(record, [Path(path)], session=session, ledger=ledger)
    return run_id, True


# ---- Setup stages (env_check, acquisition, data_assets, RAM) as one run ----


def _dig(mapping: Any, *path: str) -> Any:
    for part in path:
        if not isinstance(mapping, Mapping):
            return None
        mapping = mapping.get(part)
    return mapping


def _stage_status(result: Any, error: Any) -> str:
    if error is not None:
        return "failed"
    if result is None:
        return "not_run"
    return str(result.get("status") or "unknown")


def setup_tracking_record(
    config: ResolvedConfig,
    *,
    env_checks: Mapping[str, Mapping[str, Any]],
    acquisition: Mapping[str, Any] | None,
    data_assets: Mapping[str, Any] | None,
    ram: Mapping[str, Any] | None,
    errors: Mapping[str, BaseException | None],
    run_manifest: list[dict[str, str]],
) -> tuple[dict[str, Any], list[tuple[Path, str]]]:
    """Describe the setup stages as one run, plus every stage JSON file found in their run directories."""
    env = env_checks.get("post_deps") or env_checks.get("pre_deps") or {}
    statuses = {
        "env_check_status": _stage_status(env or None, errors.get("env_check")),
        "acquisition_status": _stage_status(acquisition, errors.get("acquisition")),
        "data_assets_status": _stage_status(data_assets, errors.get("data_assets")),
        "ram_check_status": _stage_status(ram, errors.get("ram_check")),
    }
    failed = any(value in ("failed", "fail") for value in statuses.values())
    tags = {"family": SETUP_FAMILY, "method": SETUP_METHOD, "stage": "env_check,data_assets",
            "status": "failed" if failed else "pass", **statuses}
    params = {
        "seed": config.seed,
        "gpu_name": env.get("gpu_name"),
        "gpu_count": env.get("gpu_count"),
        "compute_capability": env.get("compute_capability"),
        "precision": _dig(env, "precision", "actual"),
        "torch_version": env.get("torch_version"),
        "cuda_runtime_version": env.get("cuda_runtime_version"),
        "python_version": env.get("python_version"),
        "upstream_pinned_sha": UPSTREAM_PINNED_SHA,
        "acquisition_source": _dig(acquisition, "source"),
        "data_manifest_sha256": _dig(data_assets, "manifest_sha256"),
        "ram_variant": _dig(ram, "variant"),
    }
    params = {name: (",".join(map(str, value)) if isinstance(value, (list, tuple)) else value)
              for name, value in params.items() if value is not None}
    metrics = {
        "env_vram_total_bytes": env.get("vram_total_bytes"),
        "env_vram_free_bytes": env.get("vram_free_bytes"),
        "env_ram_total_bytes": env.get("ram_total_bytes"),
        "env_ram_available_bytes": env.get("ram_available_bytes"),
        "env_disk_total_bytes": env.get("disk_total_bytes"),
        "env_disk_free_bytes": env.get("disk_free_bytes"),
        "acquisition_elapsed_seconds": _dig(acquisition, "elapsed_seconds"),
        "acquisition_bytes_downloaded": _dig(acquisition, "bytes_downloaded"),
        "acquisition_attempts": _dig(acquisition, "attempts"),
        "data_assets_files_verified": None if data_assets is None else len(data_assets.get("digests") or {}),
        "ram_peak_used_bytes": _dig(ram, "peak", "used_bytes"),
        "ram_max_rss_bytes": _dig(ram, "max_rss_bytes"),
        "ram_retained_rss_bytes": _dig(ram, "retained_rss_bytes"),
        "ram_headroom_gib": _dig(ram, "headroom_gib"),
        "ram_load_seconds": _dig(ram, "seconds"),
    }
    metrics = {name: value for name, value in metrics.items() if value is not None}
    failures = {name: f"{type(error).__name__}: {error}"[:500] for name, error in errors.items() if error is not None}
    run_keys = [result.get("run_key") for result in env_checks.values()]
    run_keys += [entry["run_key"] for entry in run_manifest if entry.get("kind") == ASSET_STAGE]
    artifacts, seen = [], set()
    for run_key in run_keys:
        if not run_key or run_key in seen:
            continue
        seen.add(run_key)
        run_dir = config.snapshot_path(run_key).parent
        if run_dir.is_dir():
            artifacts.extend((path, run_key) for path in sorted(run_dir.glob("*.json")))
    record = {
        "run_name": f"{SETUP_FAMILY}-{SETUP_METHOD}-seed{config.seed}",
        "tags": tags,
        "params": params,
        "metrics": metrics,
        "context": {"stage_labels": sorted(env_checks), "failures": failures} if failures or env_checks else None,
        "run_status": "FAILED" if failed else "FINISHED",
    }
    return record, artifacts

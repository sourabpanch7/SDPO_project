"""C-007 MLflow experiment tracking: mirrored SQLite store, run records with step series and folder artifacts, content-hash dedupe (notebook cell 18).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from .config import (
    COLAB_DRIVE_MOUNT, ENV_TRACKING_URI, NOTEBOOK_NAME, ResolvedConfig, sanitize_uri, sanitize_value,
)
from .grading import GRADER_VERSION


MLFLOW_REQUIREMENT = "mlflow>=3.0,!=3.17.0"
TRACKING_ARTIFACT_DIR_NAME = "artifacts"
LOCAL_TRACKING_DIR = Path("/content/sdpo_code_mlflow")
METRIC_BATCH_SIZE = 900
WINDOWS_DRIVE_PATTERN = re.compile(r"^/?[A-Za-z]:[/\\]")


class TrackingError(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason


@dataclass(frozen=True)
class TrackingSession:
    tracking_uri: str
    uri_source: str
    experiment_name: str
    experiment_id: str
    artifact_location: str
    artifacts_enabled: bool
    artifact_note: str
    mlflow_version: str
    store_path: str | None  # the database file under BASE_PATH
    working_store_path: str | None  # the file MLflow writes (a local copy when mirroring)
    # The folder a relative artifact root resolves against (the store's folder under BASE_PATH); None for absolute.
    artifact_base: str | None = None
    # Log the sdpo_code.colab code and the notebooks with every run (the live setup cell turns it on).
    log_code: bool = False


def load_mlflow() -> Any:
    try:
        import mlflow
    except ImportError as exc:
        raise TrackingError("mlflow_missing", f"install {MLFLOW_REQUIREMENT} in the dependency cell") from exc
    return mlflow


def point_mlflow_at(mlflow: Any, uri: str) -> None:
    """mlflow.set_tracking_uri also exports MLFLOW_TRACKING_URI; undo that so a check's store cannot leak."""
    previous = os.environ.get(ENV_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if previous is None:
        os.environ.pop(ENV_TRACKING_URI, None)
    else:
        os.environ[ENV_TRACKING_URI] = previous


def foreign_artifact_root(location: str | None, os_name: str = os.name) -> str | None:
    if not location:
        return None
    parts = urlsplit(location)
    scheme = parts.scheme.lower()
    if len(scheme) == 1:
        path = location
    elif scheme in ("", "file"):
        path = parts.path
    else:
        return None
    if WINDOWS_DRIVE_PATTERN.match(path) is not None and os_name != "nt":
        return "the experiment's artifact root is a Windows path and this runtime is not Windows"
    return None


def is_on_drive(path: Path) -> bool:
    return str(Path(path).resolve()).startswith(str(COLAB_DRIVE_MOUNT) + os.sep)


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def setup_tracking(config: ResolvedConfig, *, environ: Mapping[str, str] | None = None, mlflow_module: Any = None,
                   local_dir: Path | None = None, force_mirror: bool = False, log_code: bool = False) -> TrackingSession:
    """Point MLflow at the store and get or create the experiment. Safe to call again."""
    environ = os.environ if environ is None else environ
    mlflow = mlflow_module or load_mlflow()
    name = config.experiment_name
    artifact_root = store_path = working = None
    if environ.get(ENV_TRACKING_URI):
        uri, source = environ[ENV_TRACKING_URI], f"env:{ENV_TRACKING_URI}"
    else:
        source = "config"
        store_path = config.tracking_store_path
        store_path.parent.mkdir(parents=True, exist_ok=True)
        working = store_path
        if config.settings.tracking.mirror_sqlite_locally and (force_mirror or is_on_drive(store_path)):
            working = Path(local_dir or LOCAL_TRACKING_DIR) / store_path.name
            working.parent.mkdir(parents=True, exist_ok=True)
            if store_path.is_file() and (not working.is_file() or store_path.stat().st_mtime > working.stat().st_mtime):
                shutil.copy2(store_path, working)
        uri = f"sqlite:///{working.as_posix()}"
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        artifact_root = (store_path.parent / TRACKING_ARTIFACT_DIR_NAME / slug).resolve().as_uri()
    point_mlflow_at(mlflow, uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        client.create_experiment(name, artifact_location=artifact_root)
        experiment = client.get_experiment_by_name(name)
    if experiment.lifecycle_stage != "active":
        raise TrackingError("experiment_deleted", f"experiment '{name}' is deleted; restore it or set another name")
    problem = foreign_artifact_root(experiment.artifact_location)
    session = TrackingSession(
        tracking_uri=uri, uri_source=source, experiment_name=name, experiment_id=experiment.experiment_id,
        artifact_location=experiment.artifact_location, artifacts_enabled=problem is None,
        artifact_note="" if problem is None else f"{problem}; artifacts are skipped, metrics are still logged",
        mlflow_version=mlflow.__version__,
        store_path=None if store_path is None else str(store_path),
        working_store_path=None if working is None else str(working),
        artifact_base=relative_artifact_base(experiment.artifact_location,
                                             store_path if store_path is not None else _sqlite_file(uri)),
        log_code=log_code,
    )
    sync_tracking_store(session)
    return session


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


def _sqlite_file(uri: str) -> str | None:
    return uri[len("sqlite:///"):] if uri.startswith("sqlite:///") else None


def sync_tracking_store(session: TrackingSession) -> None:
    """Copy the local working database back to BASE_PATH when mirroring."""
    if session.store_path and session.working_store_path and session.store_path != session.working_store_path:
        if Path(session.working_store_path).is_file():
            _copy_atomic(Path(session.working_store_path), Path(session.store_path))


def display_tracking_uri(session: TrackingSession) -> str:
    if session.uri_source == "config":
        mirrored = session.store_path != session.working_store_path
        return f"sqlite:///{session.store_path}" + (f" (working copy {session.working_store_path})" if mirrored else "")
    return sanitize_uri(session.tracking_uri)


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, Mapping):
        for name, item in value.items():
            _flatten(f"{prefix}.{name}" if prefix else str(name), item, out)
    else:
        out[prefix] = value
    return out


def config_params(config: ResolvedConfig) -> dict[str, str]:
    flat = _flatten("config", sanitize_value(config.effective_dict()), {})
    params = {name: ",".join(map(str, value)) if isinstance(value, list) else str(value) for name, value in flat.items()}
    params["config.base_path_source"] = config.base_path_source
    params["config.override_sources"] = ",".join(config.override_sources)
    return params


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def content_digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def find_logged_run(session: TrackingSession, run_name: str, digest: str, *, mlflow_module: Any = None) -> str | None:
    mlflow = mlflow_module or load_mlflow()
    runs = mlflow.MlflowClient(tracking_uri=session.tracking_uri).search_runs(
        [session.experiment_id], filter_string=f"tags.content_sha256 = '{digest}' and attributes.status = 'FINISHED'",
        max_results=50)
    for run in runs:
        if run.info.run_name == run_name:
            return run.info.run_id
    return None


def log_tracking_record(record: Mapping[str, Any], artifact_paths: Any = (), *, session: TrackingSession,
                        config: ResolvedConfig | None = None, ledger: list | None = None, mlflow_module: Any = None,
                        relog: bool = False) -> str:
    """Log one run: params, tags, metrics, step series, artifacts (files or folders). Returns the run id.

    Skips logging and returns the earlier run id when a FINISHED run with the same name and content digest exists.
    """
    mlflow = mlflow_module or load_mlflow()
    from mlflow.entities import Metric

    if mlflow.get_tracking_uri() != session.tracking_uri:
        point_mlflow_at(mlflow, session.tracking_uri)
    metrics, skipped = {}, []
    for name, value in (record.get("metrics") or {}).items():
        number = _finite_number(value)
        if number is None:
            skipped.append(name)
        else:
            metrics[name] = number
    series = {name: list(points) for name, points in (record.get("metric_series") or {}).items()}
    if record.get("digest_payload") is not None:  # stable identity (input file hashes), immune to timing metrics
        digest = content_digest({"name": record["run_name"], "payload": record["digest_payload"]})
    else:
        digest = content_digest({"name": record["run_name"], "metrics": metrics, "series": series,
                                 "params": record.get("params"), "extra": record.get("digest_extra")})
    if not relog:
        existing = find_logged_run(session, record["run_name"], digest, mlflow_module=mlflow)
        if existing is not None:
            if ledger is not None:
                ledger.append({"run_name": record["run_name"], "run_id": existing, "status": "ALREADY LOGGED",
                               "kind": (record.get("tags") or {}).get("family", "run")})
            return existing
    record_tags = {name: str(value) for name, value in (record.get("tags") or {}).items() if value is not None}
    tags = {"mlflow.source.name": NOTEBOOK_NAME, "mlflow.source.type": "NOTEBOOK", "content_sha256": digest, **record_tags}
    params = {name: str(value) for name, value in (record.get("params") or {}).items() if value is not None}
    if config is not None and record.get("include_config", True):
        params.update(config_params(config))
    run_status = record.get("run_status") or "FINISHED"
    stale = mlflow.active_run()
    if stale is not None:
        print(f"NOTE: ending run {stale.info.run_id} that an interrupted cell left active")
        mlflow.end_run(status="KILLED")
    run = mlflow.start_run(run_name=record["run_name"], experiment_id=session.experiment_id, tags=tags)
    final_status = "FAILED"
    try:
        client = mlflow.MlflowClient(tracking_uri=session.tracking_uri)
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        timestamp = int(time.time() * 1000)
        points = []
        for name, values in series.items():
            for step, value in values:
                number = _finite_number(value)
                if number is not None:
                    points.append(Metric(name, number, timestamp, int(step)))
        for start in range(0, len(points), METRIC_BATCH_SIZE):
            client.log_batch(run.info.run_id, metrics=points[start : start + METRIC_BATCH_SIZE])
        missing = []
        if session.artifacts_enabled:
            for item in artifact_paths or ():
                path, folder = item if isinstance(item, tuple) else (item, None)
                path = Path(path)
                if path.is_dir():
                    log_run_artifacts(mlflow, session, run.info, path, folder or path.name)
                elif path.is_file():
                    log_run_artifact(mlflow, session, run.info, path, folder)
                else:
                    missing.append(path.name)
            if record.get("context"):
                log_run_dict(mlflow, session, run.info, sanitize_value(dict(record["context"])), "context.json")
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
        sync_tracking_store(session)
    if ledger is not None:
        ledger.append({"run_name": record["run_name"], "run_id": run.info.run_id, "status": final_status,
                       "kind": record_tags.get("family", "run")})
    return run.info.run_id


def stage_record(config: ResolvedConfig, family: str, run_name: str, *, metrics: Mapping[str, Any],
                 params: Mapping[str, Any] | None = None,
                 tags: Mapping[str, Any] | None = None, series: Mapping[str, Any] | None = None,
                 context: Mapping[str, Any] | None = None, include_config: bool = True,
                 digest_extra: Any = None, digest_payload: Any = None, run_status: str | None = None) -> dict[str, Any]:
    """A record in the shape log_tracking_record expects, with the shared pipeline tags."""
    return {
        "run_name": run_name,
        "tags": {"family": family, "pipeline": config.settings.run_label, "grader": GRADER_VERSION,
                 "model_id": config.settings.model.model_id, **(tags or {})},
        "params": dict(params or {}),
        "metrics": dict(metrics),
        "metric_series": dict(series or {}),
        "context": dict(context or {}),
        "include_config": include_config,
        "digest_extra": digest_extra,
        "digest_payload": digest_payload,
        "run_status": run_status,
    }


def flatten_metrics(prefix: str, payload: Mapping[str, Any]) -> dict[str, float]:
    """Numeric leaves of a nested result as metrics, e.g. status_counts.pass -> status_counts_pass."""
    flat = _flatten(prefix, payload, {})
    metrics = {}
    for name, value in flat.items():
        number = _finite_number(value)
        if number is not None:
            metrics[re.sub(r"[^A-Za-z0-9_./ -]", "_", name.replace(".", "_"))] = number
    return metrics

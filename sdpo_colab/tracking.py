"""MLflow experiment setup and per-run lifecycle for the single ``sdpo-dna`` experiment.

Importing this module has no side effects: no folder, experiment, or run is created.
The notebook calls ``open_experiment`` and ``atomic_run`` explicitly.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from sdpo_colab.config import (
    ENV_TRACKING_URI,
    MAX_SEED,
    PROJECT_REVISION,
    RUN_KEY_PATTERN,
    STAGES,
    UPSTREAM_PINNED_SHA,
    ResolvedConfig,
    build_snapshot,
    collect_runtime_info,
    sanitize_uri,
    sanitize_value,
)

FAMILIES = (
    "smoke",
    "baseline",
    "stage1",
    "labeling",
    "stage2",
    "stage3",
    "eval",
    "sweep",
)
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
DEFAULT_EXPERIMENT_NAME = "Default"
RUN_NAME_PATTERN = re.compile(r"[a-z0-9]+-[A-Za-z0-9_]+-seed\d+(-beta\d+(\.\d+)?)?")
COMPARISON_GROUPS = {
    "baseline": "paper_table_1",
    "stage1": "paper_table_1",
    "stage2": "paper_table_1",
    "stage3": "paper_table_1",
    "eval": "paper_table_1",
    "sweep": "beta_sweep",
}
# Tags owned by RunSpec and atomic_run; a record never overwrites them.
RESERVED_TAGS = frozenset(
    {"experiment_family", "method", "stage", "seed", "run_key", "status", "beta"}
)
STATUS_FROM_RECORD = {
    "pass": STATUS_COMPLETED,
    "completed": STATUS_COMPLETED,
    "fail": STATUS_FAILED,
    "failed": STATUS_FAILED,
}
ARTIFACT_DIRECTORIES = {
    ".csv": "tables",
    ".json": "tables",
    ".parquet": "tables",
    ".npy": "tables",
    ".png": "figures",
    ".svg": "figures",
    ".pdf": "figures",
    ".ckpt": "models",
    ".pt": "models",
    ".pth": "models",
    ".safetensors": "models",
}
CONFIG_ARTIFACT_PATH = "configs/resolved_config.json"


class TrackingError(Exception):
    """Any tracking setup, naming, lifecycle, or snapshot failure."""


def safe_uri(value: str) -> str:
    """Return a credential-free form of a URI for messages and printed summaries."""
    if "://" not in value:
        return "<value not shown: not a URI>"
    parts = urlsplit(value)
    if "@" not in parts.netloc and not parts.query and not parts.fragment:
        return value
    return sanitize_uri(value)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise TrackingError(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}")
    return seed


def run_name(family: str, method: str, seed: int, beta: float | None = None) -> str:
    """Build ``<family>-<method>-seed<seed>[-beta<value>]`` or raise TrackingError."""
    if family not in FAMILIES:
        raise TrackingError(
            f"experiment family {family!r} is not one of {list(FAMILIES)}"
        )
    if not isinstance(method, str) or not method:
        raise TrackingError(f"method must be a non-empty string, got {method!r}")
    _validate_seed(seed)
    suffix = ""
    if beta is not None:
        if (
            isinstance(beta, bool)
            or not isinstance(beta, (int, float))
            or not math.isfinite(beta)
        ):
            raise TrackingError(f"beta must be a finite number, got {beta!r}")
        suffix = f"-beta{beta:g}"
    name = f"{family}-{method}-seed{seed}{suffix}"
    if RUN_NAME_PATTERN.fullmatch(name) is None:
        raise TrackingError(f"invalid run name {name!r}")
    return name


@dataclass(frozen=True)
class RunSpec:
    """Identity of one atomic execution."""

    family: str
    method: str
    stage: str
    seed: int
    run_key: str
    beta: float | None = None

    def __post_init__(self) -> None:
        run_name(self.family, self.method, self.seed, self.beta)
        if self.stage not in STAGES:
            raise TrackingError(f"stage {self.stage!r} is not one of {list(STAGES)}")
        if (
            not isinstance(self.run_key, str)
            or RUN_KEY_PATTERN.fullmatch(self.run_key) is None
        ):
            raise TrackingError(f"invalid run key {self.run_key!r}")

    @property
    def run_name(self) -> str:
        return run_name(self.family, self.method, self.seed, self.beta)


@dataclass(frozen=True)
class TrackingTarget:
    """Where the single experiment lives. ``experiment_id`` stays empty until it is opened."""

    store_uri: str
    db_path: Path
    artifact_root: Path
    experiment_name: str
    experiment_id: str = ""


def sqlite_uri(db_path: Path) -> str:
    """Three slashes plus a drive letter on Windows, four slashes on POSIX."""
    return "sqlite:///" + db_path.resolve().as_posix()


def resolve_target(
    config: ResolvedConfig, environ: Mapping[str, str] | None = None
) -> TrackingTarget:
    """Resolve the store location without touching the file system."""
    environ = os.environ if environ is None else environ
    db_path = config.tracking_store_path
    target = TrackingTarget(
        store_uri=sqlite_uri(db_path),
        db_path=db_path,
        artifact_root=config.tracking_artifact_path,
        experiment_name=config.experiment_name,
    )
    configured = environ.get(ENV_TRACKING_URI)
    if configured and configured != target.store_uri:
        raise TrackingError(
            f"{ENV_TRACKING_URI} points at {safe_uri(configured)} but the configuration resolves "
            f"to {safe_uri(target.store_uri)}; unset the variable or change the configuration "
            "so every run lands in one store"
        )
    return target


def assert_single_experiment(client: MlflowClient, name: str) -> None:
    """Require the active experiment list to be exactly ``[name]``."""
    active = [experiment.name for experiment in client.search_experiments()]
    if active != [name]:
        raise TrackingError(f"expected only the experiment {name!r}, found {active}")


def open_experiment(target: TrackingTarget) -> TrackingTarget:
    """Get or create the single experiment and return the target with its id set."""
    target.db_path.parent.mkdir(parents=True, exist_ok=True)
    target.artifact_root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(target.store_uri)
    client = MlflowClient(target.store_uri)
    artifact_uri = target.artifact_root.resolve().as_uri()
    experiment = client.get_experiment_by_name(target.experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            target.experiment_name, artifact_location=artifact_uri
        )
    else:
        if experiment.lifecycle_stage != "active":
            raise TrackingError(
                f"experiment {target.experiment_name!r} exists but is {experiment.lifecycle_stage}; "
                "restore or purge it before running"
            )
        location = experiment.artifact_location
        if location != artifact_uri and not location.startswith(artifact_uri + "/"):
            raise TrackingError(
                f"experiment {target.experiment_name!r} stores artifacts at {location}, "
                f"outside the configured artifact root {artifact_uri}"
            )
        experiment_id = experiment.experiment_id
    default = client.get_experiment_by_name(DEFAULT_EXPERIMENT_NAME)
    if default is not None and default.lifecycle_stage == "active":
        client.delete_experiment(default.experiment_id)
    assert_single_experiment(client, target.experiment_name)
    return replace(target, experiment_id=experiment_id)


def _identity_tags(spec: RunSpec) -> dict[str, str]:
    tags = {
        "experiment_family": spec.family,
        "method": spec.method,
        "stage": spec.stage,
        "seed": str(spec.seed),
        "run_key": spec.run_key,
        "status": STATUS_RUNNING,
    }
    if spec.beta is not None:
        tags["beta"] = f"{spec.beta:g}"
    return tags


@contextlib.contextmanager
def atomic_run(experiment_id: str, spec: RunSpec) -> Iterator[Any]:
    """Start one run for one atomic execution and end it as completed or failed."""
    if not experiment_id:
        raise TrackingError("experiment_id is empty; call open_experiment first")
    if mlflow.active_run() is not None:
        raise TrackingError(
            "a run is already active; every atomic execution needs its own run"
        )
    run = mlflow.start_run(run_name=spec.run_name, experiment_id=experiment_id)
    try:
        mlflow.set_tags(_identity_tags(spec))
        yield run
        mlflow.set_tag("status", STATUS_COMPLETED)
    except BaseException as exc:
        try:
            mlflow.set_tags(
                {
                    "status": STATUS_FAILED,
                    "failure_type": type(exc).__name__,
                    "failed_stage": spec.stage,
                }
            )
        finally:
            mlflow.end_run(status="FAILED")
        raise
    else:
        mlflow.end_run(status="FINISHED")


def log_finite_metrics(metrics: Mapping[str, float], step: int | None = None) -> None:
    """Log metrics to the active run, rejecting non-finite values before anything is logged."""
    if mlflow.active_run() is None:
        raise TrackingError("no active run; metrics are logged only inside atomic_run")
    bad = [
        key
        for key, value in metrics.items()
        if isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ]
    if bad:
        raise TrackingError(
            f"metrics {sorted(bad)} are not finite numbers; nothing was logged"
        )
    mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)


class _ReportedFailure(Exception):
    """A run whose own report says it failed; the failure is already carried by that report."""


def log_params_once(
    params: Mapping[str, Any], *, run_id: str | None = None
) -> list[str]:
    """Log parameters to the active run, refusing to change a value that is already logged.

    An identical value is a no-op. Returns the keys that were newly logged.
    """
    active = mlflow.active_run()
    if active is None:
        raise TrackingError("no active run; parameters are logged only inside a run")
    existing = MlflowClient().get_run(run_id or active.info.run_id).data.params
    fresh: dict[str, str] = {}
    for key, value in params.items():
        text = str(sanitize_value(str(value), str(key)))
        if key in existing:
            if existing[key] != text:
                raise TrackingError(
                    f"parameter {key!r} is already logged as {existing[key]!r}; "
                    f"refusing to change it to {text!r}"
                )
            continue
        fresh[key] = text
    if fresh:
        mlflow.log_params(fresh)
    return list(fresh)


def package_fingerprint(package_dir: Path | None = None) -> str:
    """SHA-256 over the relative path and content hash of every helper ``.py`` file.

    Line endings are normalised so a Windows checkout and a Linux clone agree.
    """
    root = Path(__file__).resolve().parent if package_dir is None else Path(package_dir)
    if not root.is_dir():
        raise TrackingError(f"package folder {root} does not exist")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(
            f"{path.relative_to(root).as_posix()}:{hashlib.sha256(content).hexdigest()}\n".encode()
        )
    return digest.hexdigest()


@contextlib.contextmanager
def attach_run(run_id: str) -> Iterator[Any]:
    """Reopen a finished run to add data. Its identity tags and final status are left as they were."""
    if not run_id:
        raise TrackingError("run_id is empty; nothing to attach to")
    if mlflow.active_run() is not None:
        raise TrackingError(
            "a run is already active; end it before attaching to another"
        )
    try:
        original = MlflowClient().get_run(run_id).info.status
    except MlflowException as exc:
        raise TrackingError(f"run {run_id!r} cannot be read: {exc}") from exc
    run = mlflow.start_run(run_id=run_id)
    try:
        yield run
    finally:
        mlflow.end_run(
            status=original
            if original in ("FINISHED", "FAILED", "KILLED")
            else "FINISHED"
        )


def _record_section(record: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    section = record.get(key)
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise TrackingError(f"record field {key!r} must be a mapping")
    return section


def spec_from_record(
    record: Mapping[str, Any], artifact_paths: Sequence[Path], outputs_root: Path
) -> RunSpec:
    """Build the RunSpec for a start-new-run record.

    Seed and beta come from the tags or, failing that, the parameters. The run key comes from
    the record, or else from the run folder of the first artifact, which must sit under
    ``outputs_root``.
    """
    tags, params = _record_section(record, "tags"), _record_section(record, "params")
    values = {}
    for key in ("experiment_family", "method", "stage"):
        if not tags.get(key):
            raise TrackingError(f"record tags lack {key!r}")
        values[key] = tags[key]
    seed = tags.get("seed", params.get("seed"))
    if seed is None:
        raise TrackingError("record carries no seed in its tags or parameters")
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        raise TrackingError(f"seed must be an integer, got {seed!r}") from None
    beta = tags.get("beta", params.get("beta"))
    if beta is not None:
        try:
            beta = float(beta)
        except (TypeError, ValueError):
            raise TrackingError(f"beta must be a number, got {beta!r}") from None
    run_key = record.get("run_key")
    if run_key is None:
        if not artifact_paths:
            raise TrackingError(
                "record has no run_key and no artifact to take the run folder from"
            )
        folder = Path(artifact_paths[0]).resolve().parent
        if folder.parent != Path(outputs_root).resolve():
            raise TrackingError(
                f"artifact folder {folder} is not a run folder under {outputs_root}"
            )
        run_key = folder.name
    spec = RunSpec(
        values["experiment_family"],
        values["method"],
        values["stage"],
        seed,
        run_key,
        beta,
    )
    if record.get("run_name") != spec.run_name:
        raise TrackingError(
            f"record run_name {record.get('run_name')!r} does not match {spec.run_name!r}"
        )
    return spec


def _plan_artifacts(paths: Sequence[Path]) -> list[tuple[Path, str]]:
    planned = []
    for raw in paths:
        path = Path(raw)
        directory = ARTIFACT_DIRECTORIES.get(path.suffix.lower())
        if directory is None:
            raise TrackingError(
                f"artifact {path.name!r} has no known type; use one of "
                f"{sorted(ARTIFACT_DIRECTORIES)}"
            )
        if not path.is_file():
            raise TrackingError(f"artifact {path.name!r} does not exist")
        planned.append((path, directory))
    return planned


def _clean_tags(tags: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(key): str(sanitize_value(str(value), str(key)))
        for key, value in tags.items()
        if value is not None
    }


def _log_series(series: Mapping[str, Sequence[Sequence[Any]]]) -> None:
    for name, points in series.items():
        for point in points:
            if (
                len(point) != 2
                or isinstance(point[0], bool)
                or not isinstance(point[0], int)
            ):
                raise TrackingError(
                    f"metric series {name!r} needs (integer step, value) pairs, got {point!r}"
                )
            log_finite_metrics({name: point[1]}, step=point[0])


def _log_metrics(record: Mapping[str, Any]) -> None:
    scalars = {
        key: value
        for key, value in _record_section(record, "metrics").items()
        if value is not None
    }
    if scalars:
        log_finite_metrics(scalars)
    _log_series(_record_section(record, "metric_series"))


def _map_status(record: Mapping[str, Any]) -> str:
    raw = _record_section(record, "tags").get("status")
    if raw is None:
        return STATUS_COMPLETED
    if raw not in STATUS_FROM_RECORD:
        raise TrackingError(
            f"record status {raw!r} is not one of {sorted(STATUS_FROM_RECORD)}"
        )
    return STATUS_FROM_RECORD[raw]


def make_tracking_logger(
    target: TrackingTarget,
    config: ResolvedConfig,
    *,
    precision: Mapping[str, Any] | None = None,
    source_tags: Mapping[str, Any] | None = None,
) -> Callable[[Mapping[str, Any], Sequence[Path]], str]:
    """Build ``TRACKING_LOGGER(record, artifact_paths) -> run_id`` for one tracking target.

    A record with ``run_name`` starts a new run and receives the required data of BL-012. A
    record with ``attach_to_run`` adds parameters, metrics, tags, and artifacts to an existing
    run without touching its identity tags or status. The run-name cache lives in this closure.
    """
    if not target.experiment_id:
        raise TrackingError("experiment_id is empty; call open_experiment first")
    run_ids: dict[str, str] = {}
    outputs_root = config.path("outputs")
    actual_precision = None if precision is None else precision.get("actual")

    def universal_params(spec: RunSpec) -> dict[str, Any]:
        training = config.settings.training
        values: dict[str, Any] = {"stage": spec.stage, "seed": spec.seed}
        values["beta"] = training.beta if spec.beta is None else spec.beta
        values.update(
            k=training.k,
            epochs=training.epochs,
            learning_rate=training.learning_rate,
            upstream_sha=UPSTREAM_PINNED_SHA,
            project_revision=PROJECT_REVISION,
        )
        if actual_precision is not None:
            values["precision"] = actual_precision
        return values

    def attach_universal(spec: RunSpec, record: Mapping[str, Any], status: str) -> None:
        snapshot = config.snapshot_path(spec.run_key)
        if snapshot.is_file():
            mlflow.log_artifact(str(snapshot), artifact_path="configs")
        else:
            mlflow.log_dict(
                build_snapshot(
                    config,
                    spec.run_key,
                    collect_runtime_info(),
                    status,
                    precision=precision,
                ),
                CONFIG_ARTIFACT_PATH,
            )
        supplied = _record_section(record, "params")
        log_params_once(
            {k: v for k, v in universal_params(spec).items() if k not in supplied}
        )
        tags = {"fingerprint_sha256": package_fingerprint()}
        group = COMPARISON_GROUPS.get(spec.family)
        if group is not None:
            tags["comparison_group"] = group
        supplied_tags = _record_section(record, "tags")
        for key in ("upstream_sha", "upstream_repo"):
            if source_tags and source_tags.get(key) and key not in supplied_tags:
                tags[key] = source_tags[key]
        mlflow.set_tags(_clean_tags(tags))

    def start(record: Mapping[str, Any], paths: Sequence[Path]) -> str:
        spec = spec_from_record(record, paths, outputs_root)
        status = _map_status(record)
        planned = _plan_artifacts(paths)
        try:
            with atomic_run(target.experiment_id, spec) as run:
                run_id = run.info.run_id
                run_ids[spec.run_name] = run_id
                _log_metrics(record)
                log_params_once(_record_section(record, "params"))
                mlflow.set_tags(
                    _clean_tags(
                        {
                            key: value
                            for key, value in _record_section(record, "tags").items()
                            if key not in RESERVED_TAGS
                        }
                    )
                )
                for path, directory in planned:
                    mlflow.log_artifact(str(path), artifact_path=directory)
                attach_universal(spec, record, status)
                if status == STATUS_FAILED:
                    raise _ReportedFailure(spec.run_name)
        except _ReportedFailure:
            pass
        return run_id

    def find_run_id(name: Any) -> str:
        if not isinstance(name, str) or not name:
            raise TrackingError(f"attach_to_run must be a run name, got {name!r}")
        if name in run_ids:
            return run_ids[name]
        if "'" in name:
            raise TrackingError(f"run name {name!r} cannot be searched")
        found = MlflowClient(target.store_uri).search_runs(
            [target.experiment_id],
            filter_string=f"tags.mlflow.runName = '{name}'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not found:
            raise TrackingError(f"no run named {name!r} to attach to")
        return found[0].info.run_id

    def attach(record: Mapping[str, Any], paths: Sequence[Path]) -> str:
        planned = _plan_artifacts(paths)
        run_id = find_run_id(record["attach_to_run"])
        existing = MlflowClient(target.store_uri).get_run(run_id).data.tags
        extra: dict[str, Any] = {}
        for key, value in _record_section(record, "tags").items():
            if key == "status" or value is None:
                continue
            if key in RESERVED_TAGS:
                if existing.get(key) == str(value):
                    continue
                if key != "stage":
                    raise TrackingError(
                        f"cannot change the identity tag {key!r} of run {record['attach_to_run']!r}"
                    )
                extra["attached_stage"] = value
            else:
                extra[key] = value
        with attach_run(run_id):
            _log_metrics(record)
            log_params_once(_record_section(record, "params"))
            mlflow.set_tags(_clean_tags(extra))
            for path, directory in planned:
                mlflow.log_artifact(str(path), artifact_path=directory)
        return run_id

    def logger(record: Mapping[str, Any], artifact_paths: Sequence[Path]) -> str:
        if not isinstance(record, Mapping):
            raise TrackingError("a tracking record must be a mapping")
        if ("run_name" in record) == ("attach_to_run" in record):
            raise TrackingError(
                "a tracking record needs exactly one of 'run_name' (start a run) "
                "or 'attach_to_run' (add to a run)"
            )
        paths = [Path(path) for path in artifact_paths]
        mlflow.set_tracking_uri(target.store_uri)
        return start(record, paths) if "run_name" in record else attach(record, paths)

    return logger


def verify_snapshot(db_path: Path) -> None:
    """Open a database read-only and require ``PRAGMA integrity_check`` to return ``ok``."""
    try:
        with contextlib.closing(
            sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            result = [row[0] for row in conn.execute("PRAGMA integrity_check")]
    except sqlite3.Error as exc:
        raise TrackingError(f"database {db_path.name} cannot be read: {exc}") from exc
    if result != ["ok"]:
        raise TrackingError(
            f"database {db_path.name} failed its integrity check: {result[:3]}"
        )


def snapshot_store(target: TrackingTarget, destination: Path) -> None:
    """Copy a consistent database snapshot and the artifact folder into ``destination``."""
    if not target.db_path.is_file():
        raise TrackingError(f"no database to snapshot at {target.db_path}")
    roots = (target.db_path.parent.resolve(), target.artifact_root.resolve())
    if destination.resolve() in roots or any(
        root in destination.resolve().parents for root in roots
    ):
        raise TrackingError(
            "the snapshot destination must be separate from the local store"
        )
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / target.db_path.name
    temporary = final.with_name(final.name + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        source = sqlite3.connect(str(target.db_path))
        copy = sqlite3.connect(str(temporary))
        try:
            source.backup(copy)
        finally:
            copy.close()
            source.close()
        verify_snapshot(temporary)
    except (sqlite3.Error, TrackingError) as exc:
        temporary.unlink(missing_ok=True)
        if isinstance(exc, TrackingError):
            raise
        raise TrackingError(f"could not snapshot {target.db_path.name}: {exc}") from exc
    os.replace(temporary, final)
    if target.artifact_root.is_dir():
        shutil.copytree(
            target.artifact_root,
            destination / target.artifact_root.name,
            dirs_exist_ok=True,
        )


def restore_store(source: Path, target: TrackingTarget) -> None:
    """Copy a snapshot into an empty local store. Run it before ``open_experiment``.

    Artifact URIs inside the database are absolute, so keep BASE_PATH identical across sessions.
    """
    snapshot = source / target.db_path.name
    if not snapshot.is_file():
        raise TrackingError(f"no snapshot database {target.db_path.name} in {source}")
    artifacts = source / target.artifact_root.name
    local_artifacts = target.artifact_root.is_dir() and any(
        target.artifact_root.iterdir()
    )
    if (
        target.db_path.is_file() and target.db_path.stat().st_size > 0
    ) or local_artifacts:
        raise TrackingError(
            f"refusing to overwrite the non-empty local store at {target.db_path.parent}"
        )
    verify_snapshot(snapshot)
    target.db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.db_path.with_name(target.db_path.name + ".tmp")
    shutil.copy2(snapshot, temporary)
    os.replace(temporary, target.db_path)
    if artifacts.is_dir():
        shutil.copytree(artifacts, target.artifact_root, dirs_exist_ok=True)


def started_at(epoch_ms: int) -> str:
    """Format an MLflow millisecond timestamp as an ISO-8601 UTC string."""
    return datetime.fromtimestamp(epoch_ms / 1000, tz=timezone.utc).isoformat()  # noqa: UP017


def release_store_handles() -> None:
    """Close cached SQLite connections so a store folder can be deleted (needed on Windows).

    Best effort: it relies on MLflow internals and does nothing when they are absent.
    """
    try:
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
    except ImportError:
        return
    engines = getattr(SqlAlchemyStore, "_engine_map", None)
    if engines:
        for engine in list(engines.values()):
            engine.dispose()
        engines.clear()


def run_manifest(target: TrackingTarget) -> list[dict[str, str]]:
    """List every run of the experiment with the fields the final manifest displays."""
    if not target.experiment_id:
        raise TrackingError("experiment_id is empty; call open_experiment first")
    client = MlflowClient(target.store_uri)
    runs = client.search_runs(
        [target.experiment_id], order_by=["attributes.start_time ASC"]
    )
    return [
        {
            "run_id": run.info.run_id,
            "run_name": run.info.run_name or "",
            "experiment_family": run.data.tags.get("experiment_family", ""),
            "method": run.data.tags.get("method", ""),
            "seed": run.data.tags.get("seed", ""),
            "status": run.data.tags.get("status", ""),
            "mlflow_status": run.info.status,
            "start_time": started_at(run.info.start_time),
        }
        for run in runs
    ]

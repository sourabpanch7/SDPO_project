"""BL-001 configuration authority: one BASE_PATH, schema-derived child paths, one seed for every stage, stage
budgets, and a sanitized resolved-configuration snapshot per run (notebook cells 2-4).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import dataclasses
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import re
import sys
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, get_args, get_origin
from urllib.parse import urlsplit, urlunsplit


SCHEMA_VERSION = "1.0.0"
DEFAULT_SEED = 0
MAX_SEED = 2**32 - 1
UPSTREAM_PINNED_SHA = "f244b97b711d598e5d6ed826b342379289b5efb0"
# The workspace is not a Git repository, so no project revision exists to record.
PROJECT_REVISION = "unavailable"

ENV_RUNTIME_ROOT = "RDSR_RUNTIME_ROOT"
ENV_CONFIG_OVERRIDES = "RDSR_CONFIG_OVERRIDES"
ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"

STAGES = (
    "smoke_test",
    "baseline_eval",
    "stage1_train",
    "sampling",
    "labeling",
    "stage2_train",
    "stage3_train",
    "evaluation",
    "beta_sweep",
)
SNAPSHOT_FILE_NAME = "resolved_config.json"
RUN_KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
LABEL_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,40}")
SECRET_KEY_PATTERN = re.compile(
    r"token|secret|passw|credential|api[_-]?key|authorization", re.IGNORECASE
)
REDACTED = "[REDACTED]"


class ConfigError(Exception):
    """Base class for every configuration failure."""


class UnknownOverrideError(ConfigError):
    """An override names a key that is not in the schema."""


class OverrideTypeError(ConfigError):
    """An override has the wrong type."""


class OverrideDomainError(ConfigError):
    """An override is outside the allowed numeric or string domain."""


class UnsafePathError(ConfigError):
    """A path is absolute, escapes the root, or is otherwise unsafe."""


class DecisionUnresolvedError(ConfigError):
    """A value depends on an owner decision that has not been recorded."""


class SnapshotError(ConfigError):
    """A resolved-configuration snapshot could not be written or read."""


def _spec(default: Any, provenance: str, status: str, unit: str | None = None, **domain: Any) -> Any:
    """Declare a field with default provenance, status, unit, and domain limits."""
    metadata = {"provenance": provenance, "status": status, "unit": unit, **domain}
    return field(default=default, metadata=metadata)


def _path_spec(default: str) -> Any:
    """Declare a child path that is relative to BASE_PATH and not yet checked upstream."""
    return _spec(default, "planner", "unverified", kind="relative_path")


@dataclass(frozen=True)
class PathsConfig:
    """Child locations relative to BASE_PATH. Upstream consumers are not yet traced."""

    clone: str = _path_spec("SDPO_dna")
    dataset: str = _path_spec("data/gosai")
    processed_data: str = _path_spec("data/processed")
    classifier_checkpoint: str = _path_spec("checkpoints/classifier")
    pretrained_checkpoint: str = _path_spec("checkpoints/pretrained")
    finetune_oracle_checkpoint: str = _path_spec("checkpoints/oracle_finetune")
    eval_oracle_checkpoint: str = _path_spec("checkpoints/oracle_eval")
    hydra_run_dir: str = _path_spec("hydra_runs")
    outputs: str = _path_spec("outputs")
    data_root: str = _path_spec("data_and_model")


@dataclass(frozen=True)
class TrackingConfig:
    """Tracking identity and store location. Experiment name awaits decision D2."""

    experiment_name: str | None = _spec(None, "planner", "unresolved", non_empty=True)
    store_relative_path: str = _spec(
        "mlruns/mlflow.db", "planner", "provisional", kind="relative_path"
    )


@dataclass(frozen=True)
class TrainingConfig:
    """Stage 1 requested defaults. Replace with measured values through overrides."""

    beta: float = _spec(0.5, "code-default", "provisional", gt=0)
    k: int = _spec(2000, "code-default", "provisional", ge=1)
    n: int | None = _spec(None, "planner", "unverified", ge=1)
    epochs: int = _spec(2, "code-default", "provisional", "epochs", ge=1)
    learning_rate: float = _spec(1e-5, "code-default", "provisional", gt=0)
    optimizer_steps: int = _spec(736, "code-default", "provisional", "steps", ge=1)
    # B1 beta control. 'off' holds beta fixed, which is the behaviour before the improvement work.
    beta_control: str = _spec("off", "planner", "provisional", choices=("off", "target"))
    loglik_target: float | None = _spec(None, "planner", "unresolved")
    beta_bounds: tuple[float, ...] = _spec((0.05, 5.0), "planner", "provisional", gt=0, length=2, ascending=True)
    control_interval: int = _spec(1, "planner", "provisional", "rounds", ge=1)
    control_gain: float = _spec(0.02, "planner", "provisional", gt=0)
    control_max_factor: float = _spec(2.0, "planner", "provisional", gt=1)
    control_samples: int = _spec(64, "planner", "provisional", "sequences", ge=1)
    # B3 rounds. One round of the full step budget is the single offline pass the reproduction ran.
    rounds: int = _spec(1, "planner", "provisional", "rounds", ge=1)
    steps_per_round: int | None = _spec(None, "planner", "unverified", "steps", ge=1)
    samples_per_round: int = _spec(2000, "planner", "provisional", "sequences", ge=1)
    # B4 LoRA. Rank 0 is full fine-tuning with a separate frozen reference copy.
    lora_rank: int = _spec(0, "planner", "provisional", ge=0)
    lora_alpha: float = _spec(16.0, "planner", "provisional", gt=0)
    lora_targets: tuple[str, ...] = _spec(("attn", "mlp"), "planner", "provisional", choices=("attn", "mlp", "embed", "out"))


@dataclass(frozen=True)
class SamplingConfig:
    """Sample counts and diffusion steps shared by sampling, labeling, and evaluation."""

    diffusion_steps: int = _spec(128, "prd", "provisional", "steps", ge=1)
    sample_count: int = _spec(10_000, "prd", "provisional", "samples", ge=1)
    smoke_sample_count: int = _spec(64, "prd", "provisional", "samples", ge=1)


@dataclass(frozen=True)
class BudgetConfig:
    """Requested budget window. An unmeasured default is never a compliance claim."""

    window_seconds: float = _spec(7200.0, "prd", "provisional", "seconds", gt=0)


@dataclass(frozen=True)
class MeasuredThroughputConfig:
    """Throughput inputs that stay empty until BL-009 supplies smoke-test measurements."""

    seconds_per_training_step: float | None = _spec(
        None, "measured", "unmeasured", "seconds per optimizer step", gt=0
    )
    seconds_per_sample: float | None = _spec(
        None, "measured", "unmeasured", "seconds per sequence at sampling.diffusion_steps", gt=0
    )
    seconds_per_label: float | None = _spec(
        None, "measured", "unmeasured", "seconds per labeled sequence", gt=0
    )
    setup_seconds: float | None = _spec(None, "measured", "unmeasured", "seconds", ge=0)
    drive_sync_seconds: float | None = _spec(None, "measured", "unmeasured", "seconds", ge=0)


@dataclass(frozen=True)
class EnvCheckConfig:
    """Runtime requirements read by env_check. Minimums stay provisional until BL-007 measures them."""

    requested_precision: str | None = _spec(
        None, "planner", "unresolved", choices=("fp32", "fp16", "bf16")
    )
    expected_gpu_name: str = _spec("T4", "prd", "provisional", non_empty=True)
    strict_gpu_model: bool = _spec(False, "planner", "provisional")
    min_free_vram_gib: float = _spec(10.0, "planner", "provisional", "GiB", ge=0)
    min_free_ram_gib: float = _spec(8.0, "planner", "provisional", "GiB", ge=0)
    min_free_disk_gib: float = _spec(20.0, "planner", "provisional", "GiB", ge=0)


@dataclass(frozen=True)
class DataAssetsConfig:
    """Limits read by data_assets. The RAM ceiling is the PRD NFR-P2 figure until measured on a T4 runtime."""

    ram_ceiling_gib: float = _spec(12.0, "prd", "provisional", "GiB", gt=0)


@dataclass(frozen=True)
class SmokeConfig:
    """Smoke-test limits. Ladder and repeats stay provisional until a T4 run confirms them."""

    k_ladder: tuple[int, ...] = _spec((64, 250, 500, 1000, 2000), "research", "provisional", "sequences", ge=1, ascending=True)
    timing_repeats: int = _spec(3, "research", "provisional", "count", ge=1)
    warmup_repeats: int = _spec(1, "research", "provisional", "count", ge=0)
    sample_warmup_steps: int = _spec(4, "research", "provisional", "steps", ge=1)


@dataclass(frozen=True)
class RewardConfig:
    """A1 and A3 reward shaping. The defaults are the plain fine-tuning oracle score."""

    augmentations: int = _spec(1, "planner", "provisional", "views", ge=1, le=8)
    pessimism_lambda: float = _spec(0.0, "planner", "provisional", ge=0)
    cap_quantile: float | None = _spec(None, "planner", "unresolved", gt=0, le=1)


@dataclass(frozen=True)
class PreferenceConfig:
    """A2 labelling and B2 branching. The defaults fold independent samples on raw reward margins."""

    labeling: str = _spec("margin", "planner", "provisional", choices=("margin", "zscore", "rank"))
    min_gap_quantile: float = _spec(0.0, "planner", "provisional", ge=0, lt=1)
    branch_schedule: str = _spec("off", "planner", "provisional", choices=("off", "uniform", "early", "middle", "late"))
    branches_per_prefix: int = _spec(2, "planner", "provisional", "continuations", ge=2)
    step_weight_gamma: float = _spec(0.0, "planner", "provisional", ge=0)
    step_weight_basis: str = _spec("commit", "planner", "provisional", choices=("commit", "mask"))


@dataclass(frozen=True)
class InferenceConfig:
    """C1 to C4. The defaults are one plain sample per slot with no polish and no selection."""

    best_of_n: int = _spec(1, "planner", "provisional", "candidates", ge=1)
    selection_mu: float = _spec(0.0, "planner", "provisional", ge=0)
    particles: int = _spec(1, "planner", "provisional", "particles", ge=1)
    resample_steps: int = _spec(0, "planner", "provisional", "checkpoints", ge=0)
    value_head: bool = _spec(False, "planner", "provisional")
    polish_steps: int = _spec(0, "planner", "provisional", "steps", ge=0)
    polish_fraction: float = _spec(0.0, "planner", "provisional", ge=0, lt=1)
    polish_temperature: float = _spec(1.0, "planner", "provisional", gt=0)
    temperatures: tuple[float, ...] = _spec((1.0,), "planner", "provisional", gt=0)


@dataclass(frozen=True)
class Settings:
    """Every overridable setting. BASE_PATH is selected separately and is not overridable."""

    seed: int = _spec(DEFAULT_SEED, "prd", "verified", "seed", ge=0, le=MAX_SEED)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    measured: MeasuredThroughputConfig = field(default_factory=MeasuredThroughputConfig)
    env_check: EnvCheckConfig = field(default_factory=EnvCheckConfig)
    data_assets: DataAssetsConfig = field(default_factory=DataAssetsConfig)
    smoke: SmokeConfig = field(default_factory=SmokeConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    preference: PreferenceConfig = field(default_factory=PreferenceConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def validate_relative_path(key: str, value: str) -> str:
    """Return a normalized POSIX relative path or raise UnsafePathError."""
    if not value.strip() or "\x00" in value:
        raise UnsafePathError(f"'{key}' must be a non-empty path without NUL characters")
    normalized = value.replace("\\", "/")
    windows_form = PureWindowsPath(value)
    if (
        windows_form.drive
        or windows_form.root
        or PurePosixPath(normalized).is_absolute()
        or normalized.startswith("//")
    ):
        raise UnsafePathError(f"'{key}' must be a relative path, got an absolute or drive form")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise UnsafePathError(f"'{key}' must not contain '..' traversal")
    if not parts:
        raise UnsafePathError(f"'{key}' must name a child of BASE_PATH, not the root itself")
    return PurePosixPath(normalized).as_posix()


def _check_domain(key: str, value: Any, metadata: Mapping[str, Any]) -> None:
    if value is None:
        return
    if metadata.get("non_empty") and not value.strip():
        raise OverrideDomainError(f"'{key}' must not be empty")
    if "choices" in metadata and value not in metadata["choices"]:
        raise OverrideDomainError(f"'{key}' must be one of {list(metadata['choices'])}, got {value!r}")
    if "gt" in metadata and not value > metadata["gt"]:
        raise OverrideDomainError(f"'{key}' must be greater than {metadata['gt']}, got {value}")
    if "lt" in metadata and not value < metadata["lt"]:
        raise OverrideDomainError(f"'{key}' must be below {metadata['lt']}, got {value}")
    if "ge" in metadata and not value >= metadata["ge"]:
        raise OverrideDomainError(f"'{key}' must be at least {metadata['ge']}, got {value}")
    if "le" in metadata and not value <= metadata["le"]:
        raise OverrideDomainError(f"'{key}' must be at most {metadata['le']}, got {value}")


def _coerce_tuple(spec: dataclasses.Field, value: Any, key: str) -> tuple:
    """Validate a non-empty list of one scalar type against the field's domain and length rules.

    `ascending` and `length` are opt-in, so only the fields that declare them are held to them.
    """
    members = [member for member in get_args(spec.type) if member is not Ellipsis]
    base = members[0] if members else str
    names = {int: "integers", float: "numbers", str: "strings"}
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise OverrideTypeError(f"'{key}' expects a list of {names.get(base, 'values')}, got {type(value).__name__}")
    if not value:
        raise OverrideDomainError(f"'{key}' must not be empty")
    expected_length = spec.metadata.get("length")
    if expected_length is not None and len(value) != expected_length:
        raise OverrideDomainError(f"'{key}' must hold exactly {expected_length} values, got {len(value)}")
    items = []
    for position, item in enumerate(value):
        wrong = isinstance(item, bool) or (
            not isinstance(item, int) if base is int
            else not isinstance(item, (int, float)) if base is float
            else not isinstance(item, str)
        )
        if wrong:
            raise OverrideTypeError(
                f"'{key}' expects {names.get(base, 'values')}, got {type(item).__name__} at position {position}"
            )
        if base is float:
            item = float(item)
            if not math.isfinite(item):
                raise OverrideDomainError(f"'{key}[{position}]' must be finite, got {item}")
        _check_domain(f"{key}[{position}]", item, spec.metadata)
        items.append(item)
    if spec.metadata.get("ascending") and any(later <= earlier for earlier, later in zip(items, items[1:])):
        raise OverrideDomainError(f"'{key}' must be strictly ascending, got {list(value)}")
    return tuple(items)


def _coerce(spec: dataclasses.Field, value: Any, key: str) -> Any:
    """Validate one override value against the declared type and domain."""
    if get_origin(spec.type) is tuple:
        return _coerce_tuple(spec, value, key)
    members = get_args(spec.type) or (spec.type,)
    base = next(member for member in members if member is not type(None))
    if value is None:
        if type(None) in members:
            return None
        raise OverrideTypeError(f"'{key}' does not accept null")
    if base is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise OverrideTypeError(f"'{key}' expects an integer, got {type(value).__name__}")
    elif base is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OverrideTypeError(f"'{key}' expects a number, got {type(value).__name__}")
        try:
            value = float(value)
        except OverflowError as exc:
            raise OverrideDomainError(f"'{key}' is too large to represent") from exc
        if not math.isfinite(value):
            raise OverrideDomainError(f"'{key}' must be finite, got {value}")
    elif base is bool:
        if not isinstance(value, bool):
            raise OverrideTypeError(f"'{key}' expects a boolean, got {type(value).__name__}")
    elif base is str:
        if not isinstance(value, str):
            raise OverrideTypeError(f"'{key}' expects a string, got {type(value).__name__}")
    else:
        raise ConfigError(f"schema field '{key}' has unsupported type {spec.type!r}")
    _check_domain(key, value, spec.metadata)
    if spec.metadata.get("kind") == "relative_path":
        value = validate_relative_path(key, value)
    return value


def _apply_overrides(instance: Any, overrides: Any, prefix: str = "") -> Any:
    """Return a copy of a schema dataclass with validated nested overrides applied."""
    if not isinstance(overrides, Mapping):
        raise OverrideTypeError(f"'{prefix or 'overrides'}' expects an object")
    known = {spec.name: spec for spec in fields(instance)}
    updates: dict[str, Any] = {}
    for name, value in overrides.items():
        key = f"{prefix}.{name}" if prefix else str(name)
        if name not in known:
            raise UnknownOverrideError(f"unknown override key '{key}'")
        current = getattr(instance, name)
        if is_dataclass(current):
            updates[name] = _apply_overrides(current, value, key)
        else:
            updates[name] = _coerce(known[name], value, key)
    return replace(instance, **updates)


def _reject_constant(token: str) -> Any:
    raise OverrideDomainError(f"non-finite JSON constant '{token}' is not allowed")


def _parse_overrides_json(text: str, source: str) -> Mapping[str, Any]:
    try:
        parsed = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise OverrideTypeError(f"{source}: invalid JSON ({exc.msg})") from exc
    if not isinstance(parsed, dict):
        raise OverrideTypeError(f"{source}: expected a JSON object")
    return parsed


def _normalize_root(raw: Any, source: str) -> Path:
    if isinstance(raw, str) and (not raw.strip() or "\x00" in raw):
        raise UnsafePathError(f"BASE_PATH from {source} must be a non-empty path")
    if not isinstance(raw, (str, Path)):
        raise OverrideTypeError(f"BASE_PATH from {source} must be a string or Path")
    root = Path(raw).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise UnsafePathError(f"BASE_PATH from {source} exists but is not a directory")
    return root


def _derive_child(base: Path, relative: str, key: str) -> Path:
    """Join a validated relative name to the root and reject symlink escapes."""
    candidate = base.joinpath(*PurePosixPath(relative).parts)
    if not candidate.resolve().is_relative_to(base):
        raise UnsafePathError(f"'{key}' resolves outside BASE_PATH")
    return candidate


def field_provenance(instance: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    """Map each dotted field name to its default provenance, status, and unit."""
    result: dict[str, dict[str, Any]] = {}
    for spec in fields(instance):
        key = f"{prefix}.{spec.name}" if prefix else spec.name
        value = getattr(instance, spec.name)
        if is_dataclass(value):
            result.update(field_provenance(value, key))
        else:
            result[key] = {
                "provenance": spec.metadata.get("provenance"),
                "status": spec.metadata.get("status"),
                "unit": spec.metadata.get("unit"),
            }
    return result


def _json_pure(value: Any) -> Any:
    """Turn tuples into lists so a stored snapshot compares equal to the in-memory dictionary."""
    if isinstance(value, dict):
        return {name: _json_pure(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_pure(item) for item in value]
    return value


@dataclass(frozen=True)
class ResolvedConfig:
    """The effective configuration. Later cells read values only through this object."""

    base_path: Path
    base_path_source: str
    settings: Settings
    sync_destination: Path | None
    override_sources: tuple[str, ...]

    @property
    def seed(self) -> int:
        return self.settings.seed

    @property
    def stage_seeds(self) -> dict[str, int]:
        return {stage: self.settings.seed for stage in STAGES}

    @property
    def experiment_name(self) -> str:
        name = self.settings.tracking.experiment_name
        if name is None:
            raise DecisionUnresolvedError(
                "experiment name is unresolved (decision D2); set 'tracking.experiment_name' "
                "only after the owner decision is recorded"
            )
        return name

    def relative_paths(self) -> dict[str, str]:
        mapping = {spec.name: getattr(self.settings.paths, spec.name) for spec in fields(PathsConfig)}
        mapping["tracking_store"] = self.settings.tracking.store_relative_path
        return mapping

    def derived_paths(self) -> dict[str, Path]:
        return {
            name: _derive_child(self.base_path, relative, name)
            for name, relative in self.relative_paths().items()
        }

    def path(self, name: str) -> Path:
        try:
            return self.derived_paths()[name]
        except KeyError as exc:
            raise ConfigError(f"unknown derived path '{name}'") from exc

    @property
    def tracking_store_path(self) -> Path:
        return self.path("tracking_store")

    def snapshot_path(self, run_key: str) -> Path:
        _validate_run_key(run_key)
        return self.path("outputs") / run_key / SNAPSHOT_FILE_NAME

    def effective_dict(self) -> dict[str, Any]:
        return _json_pure(dataclasses.asdict(self.settings))


def resolve_config(
    *,
    base_path: str | Path | None = None,
    sync_destination: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve defaults, then environment overrides, then argument overrides.

    BASE_PATH comes from the argument, then RDSR_RUNTIME_ROOT, then the working directory.
    It is a trusted runtime selection and cannot be set through overrides.
    """
    environ = os.environ if environ is None else environ
    if base_path is not None:
        root, root_source = _normalize_root(base_path, "argument"), "argument"
    elif environ.get(ENV_RUNTIME_ROOT):
        root = _normalize_root(environ[ENV_RUNTIME_ROOT], f"env:{ENV_RUNTIME_ROOT}")
        root_source = f"env:{ENV_RUNTIME_ROOT}"
    else:
        root, root_source = _normalize_root(Path.cwd(), "cwd"), "cwd"

    settings = Settings()
    sources = ["defaults"]
    if environ.get(ENV_CONFIG_OVERRIDES):
        source = f"env:{ENV_CONFIG_OVERRIDES}"
        settings = _apply_overrides(settings, _parse_overrides_json(environ[ENV_CONFIG_OVERRIDES], source))
        sources.append(source)
    if overrides is not None:
        settings = _apply_overrides(settings, overrides)
        sources.append("argument")

    destination = None
    if sync_destination is not None:
        destination = _validate_sync_destination(sync_destination, root)
    config = ResolvedConfig(root, root_source, settings, destination, tuple(sources))
    relative_names = list(config.relative_paths().values())
    if len(set(relative_names)) != len(relative_names):
        raise OverrideDomainError("child paths must be distinct; two fields share one location")
    config.derived_paths()
    return config


def _validate_sync_destination(value: str | Path, root: Path) -> Path:
    """The synchronization destination is a separate location, not a second root."""
    if isinstance(value, str) and (not value.strip() or "\x00" in value):
        raise UnsafePathError("'sync_destination' must be a non-empty path")
    if not isinstance(value, (str, Path)):
        raise OverrideTypeError("'sync_destination' must be a string or Path")
    destination = Path(value)
    if not destination.is_absolute():
        raise UnsafePathError("'sync_destination' must be an absolute mounted-storage path")
    resolved = destination.resolve()
    if resolved == root or resolved.is_relative_to(root) or root.is_relative_to(resolved):
        raise UnsafePathError("'sync_destination' must be separate from BASE_PATH")
    return destination


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise OverrideDomainError(f"'seed' must be an integer in [0, {MAX_SEED}], got {seed!r}")
    return seed


def seed_everything(seed: int, libraries: tuple[str, ...] = ("random",)) -> dict[str, bool]:
    """Seed only the named libraries that this run uses; report which were seeded.

    A single seed gives no variance estimate and GPU kernels may stay nondeterministic.
    """
    _validate_seed(seed)
    seeded: dict[str, bool] = {}
    for library in libraries:
        if library == "random":
            random.seed(seed)
            seeded[library] = True
        elif library == "numpy" and importlib.util.find_spec("numpy") is not None:
            import numpy

            numpy.random.seed(seed)
            seeded[library] = True
        elif library == "torch" and importlib.util.find_spec("torch") is not None:
            import torch

            torch.manual_seed(seed)
            seeded[library] = True
        elif library in ("numpy", "torch"):
            seeded[library] = False
        else:
            raise ConfigError(f"unsupported seeding library '{library}'")
    return seeded


def seed_stage(
    config: ResolvedConfig, stage: str, libraries: tuple[str, ...] = ("random",)
) -> dict[str, bool]:
    """Seed a stage from the stage-to-seed map in the effective configuration."""
    if stage not in config.stage_seeds:
        raise ConfigError(f"unknown stage '{stage}'")
    return seed_everything(config.stage_seeds[stage], libraries)


def compute_effective_budgets(settings: Settings) -> dict[str, Any]:
    """Return budget arithmetic in seconds. Unmeasured inputs yield no compliance claim.

    total = setup + steps * seconds_per_step + samples * seconds_per_sample
            + samples * seconds_per_label + drive_sync
    """
    measured = dataclasses.asdict(settings.measured)
    for name, value in measured.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise OverrideDomainError(f"'measured.{name}' must be a finite number, got {value!r}")
        if value < 0 or (value == 0 and name not in ("setup_seconds", "drive_sync_seconds")):
            raise OverrideDomainError(f"'measured.{name}' is outside its domain, got {value}")
    missing = sorted(name for name, value in measured.items() if value is None)
    window = settings.budget.window_seconds
    result: dict[str, Any] = {
        "status": "unmeasured" if missing else "measured",
        "missing_inputs": missing,
        "unit": "seconds",
        "window_seconds": window,
        "components_seconds": None,
        "total_seconds": None,
        "headroom_seconds": None,
        "fits_window": None,
        "max_stage1_steps": None,
    }
    if missing:
        return result
    samples = settings.sampling.sample_count
    components = {
        "setup": measured["setup_seconds"],
        "stage1_training": settings.training.optimizer_steps * measured["seconds_per_training_step"],
        "sampling": samples * measured["seconds_per_sample"],
        "labeling": samples * measured["seconds_per_label"],
        "drive_sync": measured["drive_sync_seconds"],
    }
    total = sum(components.values())
    fixed = total - components["stage1_training"]
    result.update(
        components_seconds=components,
        total_seconds=total,
        headroom_seconds=window - total,
        fits_window=total <= window,
        max_stage1_steps=max(0, math.floor((window - fixed) / measured["seconds_per_training_step"])),
    )
    return result


def sanitize_uri(value: str) -> str:
    """Drop credentials, query, and fragment from a URI."""
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def sanitize_value(value: Any, key: str | None = None) -> Any:
    """Redact secret-named keys and strip credentials from URI strings, recursively."""
    if key is not None and value is not None and SECRET_KEY_PATTERN.search(key):
        return REDACTED
    if isinstance(value, dict):
        return {name: sanitize_value(item, str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]
    if isinstance(value, str) and "://" in value:
        return sanitize_uri(value)
    return value


def _accelerator_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"cuda_available": False, "detail": "torch not installed"}
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "detail": "no CUDA device"}
    properties = torch.cuda.get_device_properties(0)
    return {"cuda_available": True, "name": properties.name, "memory_bytes": properties.total_memory}


def collect_runtime_info(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Software and hardware context stored in each snapshot."""
    environ = os.environ if environ is None else environ
    packages = {}
    for name in ("numpy", "torch", "mlflow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    tracking_uri = environ.get(ENV_TRACKING_URI)
    return {
        "python_version": platform.python_version(),
        "python_target_met": sys.version_info >= (3, 14),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
        "accelerator": _accelerator_info(),
        "tracking_uri": sanitize_uri(tracking_uri) if tracking_uri else None,
    }


def _validate_run_key(run_key: str) -> None:
    if not isinstance(run_key, str) or RUN_KEY_PATTERN.fullmatch(run_key) is None:
        raise SnapshotError(f"invalid run key {run_key!r}; use letters, digits, '.', '_' or '-'")


def new_run_key(stage: str, method: str, seed: int) -> str:
    """Build a unique key shaped like the PRD run name: <stage>-<method>-seed<seed>-<suffix>."""
    for label in (stage, method):
        if LABEL_PATTERN.fullmatch(label) is None:
            raise SnapshotError(f"invalid run key component {label!r}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stage}-{method}-seed{_validate_seed(seed)}-{stamp}-{uuid.uuid4().hex[:8]}"


def build_snapshot(
    config: ResolvedConfig,
    run_key: str,
    runtime_info: Mapping[str, Any],
    status: str = "started",
    failure: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the sanitized, JSON-pure snapshot of the effective configuration."""
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "run_key": run_key,
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_config": config.effective_dict(),
        "base_path": str(config.base_path),
        "base_path_source": config.base_path_source,
        "sync_destination": None if config.sync_destination is None else str(config.sync_destination),
        "derived_paths": config.relative_paths(),
        "stage_seeds": config.stage_seeds,
        "override_sources": list(config.override_sources),
        "field_provenance": field_provenance(config.settings),
        "budget": compute_effective_budgets(config.settings),
        "precision": {"requested": None, "actual": None},
        "upstream_pinned_sha": UPSTREAM_PINNED_SHA,
        "project_revision": PROJECT_REVISION,
        "runtime": dict(runtime_info),
        "failure": None if failure is None else dict(failure),
    }
    return sanitize_value(snapshot)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"snapshot is not JSON serializable: {exc}") from exc
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise SnapshotError(f"could not write snapshot {path.name}: {exc}") from exc


def write_snapshot(config: ResolvedConfig, run_key: str, runtime_info: Mapping[str, Any]) -> Path:
    """Write a new per-run snapshot. An existing run key is never overwritten."""
    path = config.snapshot_path(run_key)
    try:
        path.parent.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise SnapshotError(f"run key '{run_key}' already has a snapshot") from exc
    _atomic_write_json(path, build_snapshot(config, run_key, runtime_info))
    return path


def load_snapshot(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"could not read snapshot {path.name}: {exc}") from exc


def finalize_snapshot(path: Path, status: str, error: BaseException | None = None) -> None:
    """Record the final status in place, keeping the snapshot for failed runs."""
    if status not in ("completed", "failed"):
        raise SnapshotError(f"invalid final status '{status}'")
    snapshot = load_snapshot(path)
    snapshot["status"] = status
    snapshot["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    if error is not None:
        snapshot["failure"] = sanitize_value({"type": type(error).__name__, "message": str(error)[:500]})
    _atomic_write_json(path, snapshot)


@contextlib.contextmanager
def snapshot_run(config: ResolvedConfig, run_key: str, runtime_info: Mapping[str, Any]) -> Iterator[Path]:
    """Write the snapshot before execution, finalize its status, and re-raise failures."""
    path = write_snapshot(config, run_key, runtime_info)
    try:
        yield path
    except Exception as exc:
        finalize_snapshot(path, "failed", exc)
        raise
    finalize_snapshot(path, "completed")

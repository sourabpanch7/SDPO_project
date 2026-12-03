"""C-001 configuration authority: one BASE_PATH, derived paths, one seed, the model and sampler recipe, rollout,
training, evaluation, tracking and stage switches, with provenance per field (notebook cell 3).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, get_args, get_origin
from urllib.parse import urlsplit, urlunsplit


SCHEMA_VERSION = "1.0.0"
NOTEBOOK_NAME = "sdpo_code_colab_execution.ipynb"
DEFAULT_SEED = 0
MAX_SEED = 2**32 - 1
GIB = 1024**3

ENV_RUNTIME_ROOT = "SDPO_CODE_RUNTIME_ROOT"
ENV_CONFIG_OVERRIDES = "SDPO_CODE_CONFIG_OVERRIDES"
ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"
COLAB_DRIVE_MOUNT = Path("/content/drive")
COLAB_DRIVE_ROOT = COLAB_DRIVE_MOUNT / "MyDrive" / "sdpo_code_runs"

STAGES = ("rescore", "smoke", "baseline_eval", "rollouts", "train", "sdpo_eval")
SNAPSHOT_FILE_NAME = "resolved_config.json"
RUN_KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
LABEL_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
SECRET_KEY_PATTERN = re.compile(r"token|secret|passw|credential|api[_-]?key|authorization", re.IGNORECASE)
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


class SnapshotError(ConfigError):
    """A resolved-configuration snapshot could not be written or read."""


def _spec(default: Any, provenance: str, status: str, unit: str | None = None, **domain: Any) -> Any:
    """Declare a field with default provenance, status, unit, and domain limits."""
    metadata = {"provenance": provenance, "status": status, "unit": unit, **domain}
    if isinstance(default, (list, dict, set)):
        raise TypeError("use tuples for sequence defaults so the schema stays frozen")
    return field(default=default, metadata=metadata)


def _path_spec(default: str) -> Any:
    return _spec(default, "planner", "provisional", kind="relative_path")


@dataclass(frozen=True)
class PathsConfig:
    """Child locations relative to BASE_PATH."""

    outputs: str = _path_spec("outputs")
    legacy_runs: str = _path_spec("runs")  # where 00_baseline_eval.py and the stage-1 scripts wrote samples
    data_cache: str = _path_spec("data")


@dataclass(frozen=True)
class TrackingConfig:
    experiment_name: str = _spec("sdpo_code", "decision D-C2 (2026-11-30; renamed from SDPO-code)", "verified",
                                 non_empty=True)
    store_relative_path: str = _spec("mlruns/mlflow.db", "DNA notebook layout", "verified", kind="relative_path")
    mirror_sqlite_locally: bool = _spec(True, "planner: SQLite locking on the Drive FUSE mount", "provisional")
    relog: bool = _spec(False, "DNA notebook SEED_SUMMARY_RELOG", "verified")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = _spec("fredzzp/open-dcoder-0.5B", "stage-1 adapter_config.json", "verified", non_empty=True)
    revision: str = _spec("main", "planner", "provisional", non_empty=True)
    dtype: str = _spec("auto", "planner", "provisional", choices=("auto", "fp16", "fp32"))
    fp16_max_mean_abs_logprob_diff: float = _spec(0.05, "planner", "provisional", "nats per token", gt=0)
    mask_token: str = _spec("<M>", "tokenizer_config.json (id 151665)", "verified", non_empty=True)


@dataclass(frozen=True)
class SamplerConfig:
    """The Open-dLLM eval recipe (eval/eval_completion/run_eval.sh and eval.py defaults) used by stage 1."""

    alg: str = _spec("p2", "Open-dLLM run_eval.sh", "verified", choices=("p2",))
    max_new_tokens: int = _spec(128, "Open-dLLM run_eval.sh", "verified", "tokens", ge=1)
    steps: int = _spec(128, "Open-dLLM run_eval.sh", "verified", "steps", ge=1)
    temperature: float = _spec(0.8, "Open-dLLM run_eval.sh", "verified", ge=0)
    top_p: float = _spec(0.95, "Open-dLLM run_eval.sh", "verified", gt=0, le=1)
    top_k: int = _spec(200, "Open-dLLM eval.py default", "verified", ge=0)
    alg_temp: float = _spec(0.5, "Open-dLLM eval.py default (p2 does not read it)", "verified", ge=0)


@dataclass(frozen=True)
class RolloutConfig:
    dataset: str = _spec("mbpp_full_train", "decision D-C1", "verified", choices=("mbpp_full_train",))
    group_size: int = _spec(4, "planner (T4 budget)", "provisional", "completions per prompt", ge=2)
    max_prompts: int | None = _spec(None, "planner", "provisional", "prompts", ge=1)
    max_prompt_tokens: int = _spec(512, "planner", "provisional", "tokens", ge=8)
    reward: str = _spec("fraction", "planner", "provisional", choices=("fraction", "binary"))
    steps: int | None = _spec(None, "planner (None = sampler.steps)", "provisional", "steps", ge=1)
    exec_timeout_seconds: float = _spec(8.0, "stage-1 eval_config", "verified", "seconds", gt=0)


@dataclass(frozen=True)
class TrainingConfig:
    beta: float = _spec(0.5, "stage-1 train_summary.json", "verified", gt=0)
    reward_scale: float = _spec(1.0, "SDPO Eq. 9 (no reward normalisation)", "provisional", gt=0)
    learning_rate: float = _spec(1e-4, "stage-1 train_summary.json", "verified", gt=0)
    epochs: int = _spec(3, "planner", "provisional", "epochs", ge=1)
    groups_per_step: int = _spec(4, "stage-1 batch_size", "provisional", "groups", ge=1)
    max_optimizer_steps: int | None = _spec(None, "planner", "provisional", "steps", ge=1)
    warmup_steps: int = _spec(10, "planner", "provisional", "steps", ge=0)
    min_lr_ratio: float = _spec(0.1, "planner (cosine floor)", "provisional", ge=0, le=1)
    max_grad_norm: float = _spec(1.0, "planner", "provisional", gt=0)
    t_min: float = _spec(0.1, "planner (bounds the 1/w(t) weight)", "provisional", gt=0, lt=1)
    skip_uniform_groups: bool = _spec(True, "planner (T4 budget)", "provisional")
    lora_r: int = _spec(16, "stage-1 adapter_config.json", "verified", ge=1)
    lora_alpha: int = _spec(32, "stage-1 adapter_config.json", "verified", ge=1)
    lora_dropout: float = _spec(0.05, "stage-1 adapter_config.json", "verified", ge=0, lt=1)
    lora_target_modules: tuple[str, ...] = _spec(
        ("q_proj", "k_proj", "v_proj", "o_proj"), "stage-1 adapter_config.json", "verified", non_empty=True
    )
    checkpoint_every: int = _spec(25, "planner", "provisional", "steps", ge=1)


@dataclass(frozen=True)
class EvalConfig:
    benchmarks: tuple[str, ...] = _spec(
        ("humaneval",), "planner (T4 budget)", "provisional", choices=("humaneval", "mbpp_sanitized_test")
    )
    samples_per_task: int = _spec(1, "stage-1 pass@1 protocol", "verified", "samples", ge=1)
    max_problems: int | None = _spec(None, "planner", "provisional", "problems", ge=1)
    exec_timeout_seconds: float = _spec(8.0, "stage-1 eval_config", "verified", "seconds", gt=0)


@dataclass(frozen=True)
class RescoreConfig:
    """Optional paired comparison of two old sample files, relative to BASE_PATH."""

    baseline_file: str | None = _spec(None, "planner", "unverified", kind="relative_path")
    candidate_file: str | None = _spec(None, "planner", "unverified", kind="relative_path")


@dataclass(frozen=True)
class StagesConfig:
    rescore: bool = _spec(True, "planner", "provisional")
    baseline_eval: bool = _spec(True, "planner", "provisional")
    rollouts: bool = _spec(True, "planner", "provisional")
    train: bool = _spec(True, "planner", "provisional")
    sdpo_eval: bool = _spec(True, "planner", "provisional")


@dataclass(frozen=True)
class EnvCheckConfig:
    expected_gpu_name: str = _spec("T4", "DNA notebook", "provisional", non_empty=True)
    require_gpu: bool = _spec(True, "planner", "provisional")
    min_free_vram_gib: float = _spec(8.0, "planner", "provisional", "GiB", ge=0)
    min_free_disk_gib: float = _spec(10.0, "planner", "provisional", "GiB", ge=0)


@dataclass(frozen=True)
class Settings:
    """Every overridable setting. BASE_PATH is selected separately and is not overridable."""

    seed: int = _spec(DEFAULT_SEED, "DNA notebook", "verified", "seed", ge=0, le=MAX_SEED)
    run_label: str = _spec("sdpo-code-r1", "planner", "provisional", pattern=LABEL_PATTERN)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    rescore: RescoreConfig = field(default_factory=RescoreConfig)
    stages: StagesConfig = field(default_factory=StagesConfig)
    env_check: EnvCheckConfig = field(default_factory=EnvCheckConfig)


def validate_relative_path(key: str, value: str) -> str:
    """Return a normalized POSIX relative path or raise UnsafePathError."""
    if not value.strip() or "\x00" in value:
        raise UnsafePathError(f"'{key}' must be a non-empty path without NUL characters")
    normalized = value.replace("\\", "/")
    windows_form = PureWindowsPath(value)
    if windows_form.drive or windows_form.root or PurePosixPath(normalized).is_absolute():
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
    if metadata.get("non_empty") and isinstance(value, str) and not value.strip():
        raise OverrideDomainError(f"'{key}' must not be empty")
    if "pattern" in metadata and re.fullmatch(metadata["pattern"], value) is None:
        raise OverrideDomainError(f"'{key}' must match {metadata['pattern']}, got {value!r}")
    if "choices" in metadata and value not in metadata["choices"]:
        raise OverrideDomainError(f"'{key}' must be one of {list(metadata['choices'])}, got {value!r}")
    if "gt" in metadata and not value > metadata["gt"]:
        raise OverrideDomainError(f"'{key}' must be greater than {metadata['gt']}, got {value}")
    if "lt" in metadata and not value < metadata["lt"]:
        raise OverrideDomainError(f"'{key}' must be less than {metadata['lt']}, got {value}")
    if "ge" in metadata and not value >= metadata["ge"]:
        raise OverrideDomainError(f"'{key}' must be at least {metadata['ge']}, got {value}")
    if "le" in metadata and not value <= metadata["le"]:
        raise OverrideDomainError(f"'{key}' must be at most {metadata['le']}, got {value}")


def _coerce_scalar(base: type, value: Any, key: str, metadata: Mapping[str, Any]) -> Any:
    if base is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise OverrideTypeError(f"'{key}' expects an integer, got {type(value).__name__}")
    elif base is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OverrideTypeError(f"'{key}' expects a number, got {type(value).__name__}")
        value = float(value)
        if not math.isfinite(value):
            raise OverrideDomainError(f"'{key}' must be finite, got {value}")
    elif base is bool:
        if not isinstance(value, bool):
            raise OverrideTypeError(f"'{key}' expects a boolean, got {type(value).__name__}")
    elif base is str:
        if not isinstance(value, str):
            raise OverrideTypeError(f"'{key}' expects a string, got {type(value).__name__}")
    else:
        raise ConfigError(f"schema field '{key}' has unsupported type {base!r}")
    _check_domain(key, value, metadata)
    if metadata.get("kind") == "relative_path":
        value = validate_relative_path(key, value)
    return value


def _coerce(spec: dataclasses.Field, value: Any, key: str) -> Any:
    """Validate one override value against the declared type and domain."""
    if get_origin(spec.type) is tuple:
        item_type = get_args(spec.type)[0]
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise OverrideTypeError(f"'{key}' expects a list, got {type(value).__name__}")
        if not value:
            raise OverrideDomainError(f"'{key}' must not be empty")
        items = [_coerce_scalar(item_type, item, f"{key}[{i}]", spec.metadata) for i, item in enumerate(value)]
        if len(set(items)) != len(items):
            raise OverrideDomainError(f"'{key}' has duplicates")
        return tuple(items)
    members = get_args(spec.type) or (spec.type,)
    base = next(member for member in members if member is not type(None))
    if value is None:
        if type(None) in members:
            return None
        raise OverrideTypeError(f"'{key}' does not accept null")
    return _coerce_scalar(base, value, key, spec.metadata)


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
        updates[name] = _apply_overrides(current, value, key) if is_dataclass(current) else _coerce(known[name], value, key)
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


def _validate_schema_defaults(instance: Any, prefix: str = "") -> None:
    """Run the domain checks on the defaults too, so a bad default fails as loudly as a bad override."""
    for spec in fields(instance):
        key = f"{prefix}.{spec.name}" if prefix else spec.name
        value = getattr(instance, spec.name)
        if is_dataclass(value):
            _validate_schema_defaults(value, key)
        else:
            _coerce(spec, list(value) if isinstance(value, tuple) else value, key)


def field_provenance(instance: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for spec in fields(instance):
        key = f"{prefix}.{spec.name}" if prefix else spec.name
        value = getattr(instance, spec.name)
        if is_dataclass(value):
            result.update(field_provenance(value, key))
        else:
            result[key] = {name: spec.metadata.get(name) for name in ("provenance", "status", "unit")}
    return result


def _json_pure(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: _json_pure(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_pure(item) for item in value]
    return value


def _derive_child(base: Path, relative: str, key: str) -> Path:
    candidate = base.joinpath(*PurePosixPath(relative).parts)
    if not candidate.resolve().is_relative_to(base):
        raise UnsafePathError(f"'{key}' resolves outside BASE_PATH")
    return candidate


def _normalize_root(raw: Any, source: str) -> Path:
    if isinstance(raw, str) and (not raw.strip() or "\x00" in raw):
        raise UnsafePathError(f"BASE_PATH from {source} must be a non-empty path")
    if not isinstance(raw, (str, Path)):
        raise OverrideTypeError(f"BASE_PATH from {source} must be a string or Path")
    root = Path(raw).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise UnsafePathError(f"BASE_PATH from {source} exists but is not a directory")
    return root


@dataclass(frozen=True)
class ResolvedConfig:
    """The effective configuration. Later cells read values only through this object."""

    base_path: Path
    base_path_source: str
    settings: Settings
    override_sources: tuple[str, ...]

    @property
    def seed(self) -> int:
        return self.settings.seed

    @property
    def experiment_name(self) -> str:
        return self.settings.tracking.experiment_name

    def relative_paths(self) -> dict[str, str]:
        mapping = {spec.name: getattr(self.settings.paths, spec.name) for spec in fields(PathsConfig)}
        mapping["tracking_store"] = self.settings.tracking.store_relative_path
        mapping["run_dir"] = f"{self.settings.paths.outputs}/{self.settings.run_label}"
        mapping["rescore_dir"] = f"{self.settings.paths.outputs}/rescore"
        return mapping

    def derived_paths(self) -> dict[str, Path]:
        return {name: _derive_child(self.base_path, rel, name) for name, rel in self.relative_paths().items()}

    def path(self, name: str) -> Path:
        try:
            return self.derived_paths()[name]
        except KeyError as exc:
            raise ConfigError(f"unknown derived path '{name}'") from exc

    def run_path(self, *parts: str) -> Path:
        """A file or folder inside outputs/<run_label>/."""
        for part in parts:
            validate_relative_path("run_path", part)
        return self.path("run_dir").joinpath(*parts)

    def base_relative(self, relative: str | None) -> Path | None:
        return None if relative is None else _derive_child(self.base_path, relative, relative)

    @property
    def tracking_store_path(self) -> Path:
        return self.path("tracking_store")

    def snapshot_path(self, run_key: str) -> Path:
        if RUN_KEY_PATTERN.fullmatch(run_key) is None:
            raise SnapshotError(f"invalid run key {run_key!r}")
        return self.run_path("snapshots", run_key, SNAPSHOT_FILE_NAME)

    def effective_dict(self) -> dict[str, Any]:
        return _json_pure(dataclasses.asdict(self.settings))


def default_base_path(environ: Mapping[str, str]) -> tuple[Path, str]:
    if environ.get(ENV_RUNTIME_ROOT):
        return _normalize_root(environ[ENV_RUNTIME_ROOT], f"env:{ENV_RUNTIME_ROOT}"), f"env:{ENV_RUNTIME_ROOT}"
    if COLAB_DRIVE_ROOT.parent.is_dir():
        return _normalize_root(COLAB_DRIVE_ROOT, "colab-drive"), "colab-drive"
    return _normalize_root(Path.cwd() / "sdpo_code_runs", "cwd"), "cwd"


def resolve_config(
    *,
    base_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve defaults, then environment overrides, then argument overrides."""
    environ = os.environ if environ is None else environ
    if base_path is not None:
        root, root_source = _normalize_root(base_path, "argument"), "argument"
    else:
        root, root_source = default_base_path(environ)
    settings = Settings()
    _validate_schema_defaults(settings)
    sources = ["defaults"]
    if environ.get(ENV_CONFIG_OVERRIDES):
        source = f"env:{ENV_CONFIG_OVERRIDES}"
        settings = _apply_overrides(settings, _parse_overrides_json(environ[ENV_CONFIG_OVERRIDES], source))
        sources.append(source)
    if overrides:
        settings = _apply_overrides(settings, overrides)
        sources.append("argument")
    config = ResolvedConfig(root, root_source, settings, tuple(sources))
    relative_names = list(config.relative_paths().values())
    if len(set(relative_names)) != len(relative_names):
        raise OverrideDomainError("child paths must be distinct; two fields share one location")
    config.derived_paths()
    for name in ("baseline_file", "candidate_file"):
        config.base_relative(getattr(settings.rescore, name))
    return config


# ---- seeds, sanitizing, snapshots ----


def derive_seed(*parts: Any) -> int:
    """A stable 63-bit seed from the run seed and a key such as ('eval', 'HumanEval/7')."""
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


def seed_everything(seed: int) -> dict[str, bool]:
    random.seed(seed)
    seeded = {"random": True}
    for name in ("numpy", "torch"):
        seeded[name] = importlib.util.find_spec(name) is not None
    if seeded["numpy"]:
        import numpy

        numpy.random.seed(seed % 2**32)
    if seeded["torch"]:
        import torch

        torch.manual_seed(seed)
    return seeded


def sanitize_uri(value: str) -> str:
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


def collect_runtime_info() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "torch", "transformers", "peft", "mlflow", "datasets", "human-eval", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    accelerator: dict[str, Any] = {"cuda_available": False}
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            accelerator = {"cuda_available": True, "name": properties.name, "memory_bytes": properties.total_memory,
                           "capability": f"{properties.major}.{properties.minor}"}
    return {"python_version": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "accelerator": accelerator}


def new_run_key(stage: str, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stage}-seed{seed}-{stamp}-{uuid.uuid4().hex[:8]}"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{path.name} is not JSON serializable: {exc}") from exc
    atomic_write_text(path, text + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_snapshot(config: ResolvedConfig, run_key: str, runtime_info: Mapping[str, Any]) -> dict[str, Any]:
    return sanitize_value({
        "schema_version": SCHEMA_VERSION,
        "run_key": run_key,
        "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_config": config.effective_dict(),
        "base_path": str(config.base_path),
        "base_path_source": config.base_path_source,
        "derived_paths": config.relative_paths(),
        "override_sources": list(config.override_sources),
        "field_provenance": field_provenance(config.settings),
        "runtime": dict(runtime_info),
        "failure": None,
    })


def write_snapshot(config: ResolvedConfig, run_key: str, runtime_info: Mapping[str, Any]) -> Path:
    path = config.snapshot_path(run_key)
    if path.exists():
        raise SnapshotError(f"run key '{run_key}' already has a snapshot")
    atomic_write_json(path, build_snapshot(config, run_key, runtime_info))
    return path


def finalize_snapshot(path: Path, status: str, error: BaseException | None = None, extra: Mapping[str, Any] | None = None) -> None:
    if status not in ("completed", "failed"):
        raise SnapshotError(f"invalid final status '{status}'")
    snapshot = read_json(path)
    snapshot["status"] = status
    snapshot["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    if error is not None:
        snapshot["failure"] = sanitize_value({"type": type(error).__name__, "message": str(error)[:500]})
    if extra:
        snapshot["results"] = sanitize_value(dict(extra))
    atomic_write_json(path, snapshot)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, ignoring a torn last line left by an interrupted append."""
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number == len(lines):
                print(f"NOTE: ignoring a torn last line in {path.name}")
                continue
            raise
    return rows


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

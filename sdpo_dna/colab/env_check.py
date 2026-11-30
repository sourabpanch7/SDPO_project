"""BL-002 runtime verification (`env_check`): GPU, precision, RAM and disk gates (notebook cell 9).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import importlib.metadata
import platform
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    _atomic_write_json, build_snapshot, ConfigError, new_run_key, ResolvedConfig, sanitize_value,
    SnapshotError,
)


ENV_CHECK_SCHEMA_VERSION = "1.0.0"
ENV_CHECK_FILE_NAME = "env_check.json"
GIB = 1024**3
NATIVE_BF16_CAPABILITY = (8, 0)
PRECISION_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
ENV_CHECK_REASONS = (
    "torch_missing",
    "no_gpu",
    "cpu_only_torch",
    "bf16_emulated",
    "precision_signal_conflict",
    "precision_mismatch",
    "precision_probe_failed",
    "low_free_vram",
    "low_free_ram",
    "low_free_disk",
    "ram_unavailable",
    "unexpected_gpu",
)


class EnvCheckError(ConfigError):
    """A runtime requirement failed. `reason` is a stable code; `result` is the stored record."""

    def __init__(self, reason: str, detail: str, result: dict[str, Any] | None = None) -> None:
        if reason not in ENV_CHECK_REASONS:
            raise ValueError(f"unknown env_check reason {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.result = result


def _read_meminfo() -> str:
    return Path("/proc/meminfo").read_text(encoding="utf-8")


@dataclass(frozen=True)
class RuntimeProbe:
    """Every library and hardware read in env_check goes through these callables.

    Imports are lazy so a missing torch or psutil becomes a named failure, and tests can pass
    fakes to exercise failure paths without hardware.
    """

    load_torch: Callable[[], Any] = lambda: importlib.import_module("torch")
    load_psutil: Callable[[], Any] = lambda: importlib.import_module("psutil")
    disk_usage: Callable[[str], Any] = shutil.disk_usage
    read_meminfo: Callable[[], str] = _read_meminfo


def _read_ram(probe: RuntimeProbe) -> tuple[int, int, str]:
    """Return total bytes, available bytes, and the source, or raise ram_unavailable."""
    try:
        memory = probe.load_psutil().virtual_memory()
        return int(memory.total), int(memory.available), "psutil"
    except ImportError:
        pass
    try:
        text = probe.read_meminfo()
    except OSError as exc:
        raise EnvCheckError("ram_unavailable", f"psutil is missing and /proc/meminfo is unreadable ({exc})") from exc
    kib: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            kib[name] = int(parts[0])
    if "MemTotal" not in kib or "MemAvailable" not in kib:
        raise EnvCheckError("ram_unavailable", "psutil is missing and /proc/meminfo lacks MemTotal or MemAvailable")
    return kib["MemTotal"] * 1024, kib["MemAvailable"] * 1024, "/proc/meminfo"


def _existing_ancestor(path: Path) -> Path:
    """The volume that holds BASE_PATH, even before BASE_PATH exists."""
    return next((candidate for candidate in (path, *path.parents) if candidate.exists()), path)


def _bf16_signals(torch: Any, capability: tuple[int, ...]) -> dict[str, bool | None]:
    """Independent native-bf16 signals. A signal the installed PyTorch cannot give is None."""
    signals: dict[str, bool | None] = {
        "compute_capability_native": capability >= NATIVE_BF16_CAPABILITY,
        "no_emulation_flag": None,
    }
    try:
        signals["no_emulation_flag"] = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except (TypeError, AttributeError):
        pass  # An older PyTorch has no including_emulation keyword, so capability is the only signal.
    return signals


def _probe_dtype(torch: Any, requested: str) -> str:
    """Run a tiny GPU matmul in the requested dtype and return the observed output dtype name."""
    dtype = getattr(torch, PRECISION_DTYPES[requested])
    device = torch.device("cuda", 0)
    left = right = product = None
    try:
        left = torch.ones((8, 8), device=device, dtype=dtype)
        right = torch.ones((8, 8), device=device, dtype=dtype)
        product = left @ right
        torch.cuda.synchronize(device)
        return str(product.dtype).removeprefix("torch.")
    finally:
        del left, right, product
        torch.cuda.empty_cache()


def collect_env_check(
    config: ResolvedConfig, probe: RuntimeProbe | None = None, stage_label: str = "pre_deps"
) -> dict[str, Any]:
    """Collect and judge runtime facts. Failures are recorded, not raised, so they can be stored."""
    probe = probe or RuntimeProbe()
    needs = config.settings.env_check
    result: dict[str, Any] = {
        "schema_version": ENV_CHECK_SCHEMA_VERSION,
        "stage_label": stage_label,
        "run_key": None,
        "status": "not_run",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        # Read directly: collect_runtime_info would import torch and query the GPU outside the probe.
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_target_met": sys.version_info >= (3, 14),
        "platform": platform.platform(),
        "torch_version": None,
        "cuda_runtime_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "gpu_count": None,
        "compute_capability": None,
        "vram_total_bytes": None,
        "vram_free_bytes": None,
        "ram_total_bytes": None,
        "ram_available_bytes": None,
        "ram_source": None,
        "disk_path": None,
        "disk_total_bytes": None,
        "disk_free_bytes": None,
        "thresholds_gib": {
            "min_free_vram_gib": needs.min_free_vram_gib,
            "min_free_ram_gib": needs.min_free_ram_gib,
            "min_free_disk_gib": needs.min_free_disk_gib,
        },
        "precision": {
            "requested": needs.requested_precision,
            "actual": None,
            "actual_dtype": None,
            "native_bf16": None,
            "signals": None,
            "signals_used": [],
            "recommendation": None,
        },
        "failures": [],
        "warnings": [],
    }
    precision: dict[str, Any] = result["precision"]

    def fail(reason: str, detail: str) -> None:
        result["failures"].append({"reason": reason, "message": detail})

    def warn(reason: str, detail: str) -> None:
        result["warnings"].append({"reason": reason, "message": detail})

    def gather() -> None:
        if not result["python_target_met"]:
            warn(
                "python-3.14-target-not-met",
                f"runtime reports Python {result['python_version']}; the kernel Python is not replaced",
            )
        try:
            torch = probe.load_torch()
        except ImportError as exc:
            fail("torch_missing", f"torch cannot be imported ({exc}); install it, restart, and rerun env_check")
            return
        result["torch_version"] = str(torch.__version__)
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        result["cuda_runtime_version"] = None if cuda_version is None else str(cuda_version)
        available = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if available else 0
        result["gpu_count"] = count
        if not available or count == 0:
            hint = " The installed torch is a CPU-only build; install a CUDA build." if cuda_version is None else ""
            fail(
                "no_gpu",
                f"no CUDA GPU is visible (is_available={available}, device_count={count}); "
                f"select a GPU runtime.{hint}",
            )
            return
        if cuda_version is None:
            fail("cpu_only_torch", "torch.version.cuda is None; fix the torch install, not the runtime")
            return

        name = str(torch.cuda.get_device_name(0))
        capability = tuple(int(part) for part in torch.cuda.get_device_capability(0))
        free_vram, total_vram = torch.cuda.mem_get_info(0)
        result.update(
            gpu_name=name,
            compute_capability=list(capability),
            vram_total_bytes=int(total_vram),
            vram_free_bytes=int(free_vram),
        )
        try:
            cudnn_version = torch.backends.cudnn.version()
            result["cudnn_version"] = None if cudnn_version is None else int(cudnn_version)
        except AttributeError:
            pass  # cuDNN is optional context, not a requirement.
        if needs.expected_gpu_name.lower() not in name.lower():
            detail = f"GPU '{name}' does not contain the expected '{needs.expected_gpu_name}'"
            if needs.strict_gpu_model:
                fail("unexpected_gpu", detail)
            else:
                warn("unexpected_gpu", detail)

        try:
            ram_total, ram_available, ram_source = _read_ram(probe)
            result.update(ram_total_bytes=ram_total, ram_available_bytes=ram_available, ram_source=ram_source)
        except EnvCheckError as exc:
            fail(exc.reason, exc.detail)
        disk_path = _existing_ancestor(config.base_path)
        usage = probe.disk_usage(str(disk_path))
        result.update(disk_path=str(disk_path), disk_total_bytes=int(usage.total), disk_free_bytes=int(usage.free))

        for reason, label, observed, minimum in (
            ("low_free_vram", "free VRAM", result["vram_free_bytes"], needs.min_free_vram_gib),
            ("low_free_ram", "available RAM", result["ram_available_bytes"], needs.min_free_ram_gib),
            ("low_free_disk", "free disk", result["disk_free_bytes"], needs.min_free_disk_gib),
        ):
            if observed is not None and observed < minimum * GIB:
                fail(reason, f"{label} {observed / GIB:.2f} GiB is below the configured minimum {minimum:.2f} GiB")

        signals = _bf16_signals(torch, capability)
        known = [value for value in signals.values() if value is not None]
        precision.update(signals=signals, signals_used=[key for key, value in signals.items() if value is not None])
        if len(set(known)) > 1:
            fail("precision_signal_conflict", f"bf16 signals disagree on {name} {capability}: {signals}")
            return
        precision["native_bf16"] = known[0]
        requested = precision["requested"]
        if requested == "bf16" and not known[0]:
            fail(
                "bf16_emulated",
                f"bf16 requested but {name} {capability} has no native bf16 and would emulate it; request fp32 or fp16",
            )
            return
        if requested is None:
            precision["recommendation"] = (
                "bf16 is native here; the owner chooses and BL-010 measures"
                if known[0]
                else "fp32 or fp16; the owner chooses and BL-010 measures"
            )
            return
        try:
            observed_name = _probe_dtype(torch, requested)
        except Exception as exc:  # noqa: BLE001 - any GPU failure here must become a stored failure.
            fail("precision_probe_failed", f"{requested} probe raised {type(exc).__name__}: {exc}")
            return
        by_name = {dtype_name: label for label, dtype_name in PRECISION_DTYPES.items()}
        precision.update(actual=by_name.get(observed_name, observed_name), actual_dtype=f"torch.{observed_name}")
        if precision["actual"] != requested:
            fail("precision_mismatch", f"requested {requested} but the probe produced torch.{observed_name}")

    gather()
    result["status"] = "fail" if result["failures"] else "pass"
    return sanitize_value(result)


def _gib(value: int | None) -> str:
    return "n/a" if value is None else f"{value / GIB:.2f} GiB"


def format_env_check(result: Mapping[str, Any]) -> str:
    """Render the stored dictionary as a readable table."""
    precision = result["precision"]
    rows = [
        ("status", result["status"]),
        ("python", f"{result['python_version']} ({result['python_implementation']}), 3.14 target met: {result['python_target_met']}"),
        ("platform", result["platform"]),
        ("torch", result["torch_version"]),
        ("cuda runtime", result["cuda_runtime_version"]),
        ("cudnn", result["cudnn_version"]),
        ("gpu", f"{result['gpu_name']} (count {result['gpu_count']}, capability {result['compute_capability']})"),
        ("vram free / total", f"{_gib(result['vram_free_bytes'])} / {_gib(result['vram_total_bytes'])}"),
        ("ram avail / total", f"{_gib(result['ram_available_bytes'])} / {_gib(result['ram_total_bytes'])} ({result['ram_source']})"),
        ("disk free / total", f"{_gib(result['disk_free_bytes'])} / {_gib(result['disk_total_bytes'])} ({result['disk_path']})"),
        ("precision requested", precision["requested"]),
        ("precision actual", precision["actual"]),
        ("native bf16", f"{precision['native_bf16']} (signals: {precision['signals']})"),
        ("recommendation", precision["recommendation"]),
    ]
    lines = [f"env_check [{result['stage_label']}]"]
    lines += [f"  {label:<20} {value}" for label, value in rows]
    lines += [f"  FAIL {item['reason']}: {item['message']}" for item in result["failures"]]
    lines += [f"  WARN {item['reason']}: {item['message']}" for item in result["warnings"]]
    return "\n".join(lines)


def write_env_check(config: ResolvedConfig, result: dict[str, Any], run_key: str) -> Path:
    """Write env_check.json and the BL-001 snapshot, with the precision record merged in."""
    snapshot_path = config.snapshot_path(run_key)
    try:
        snapshot_path.parent.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise SnapshotError(f"could not create run directory for '{run_key}': {exc}") from exc
    path = snapshot_path.parent / ENV_CHECK_FILE_NAME
    _atomic_write_json(path, result)
    first_failure = result["failures"][0] if result["failures"] else None
    snapshot = build_snapshot(
        config,
        run_key,
        {key: value for key, value in result.items() if key != "precision"},
        status="failed" if first_failure else "completed",
        failure=None if first_failure is None else {"type": "EnvCheckError", "message": first_failure["message"]},
    )
    snapshot["precision"] = sanitize_value(result["precision"])
    _atomic_write_json(snapshot_path, snapshot)
    return path


def run_env_check(
    config: ResolvedConfig,
    probe: RuntimeProbe | None = None,
    *,
    stage_label: str = "pre_deps",
    write: bool = True,
    echo: bool = True,
) -> dict[str, Any]:
    """Collect, store, and print the check, then raise EnvCheckError for the first failure.

    The result is written before the error is raised so a failed run keeps its evidence.
    """
    result = collect_env_check(config, probe, stage_label)
    storage_error: SnapshotError | None = None
    if write:
        result["run_key"] = new_run_key("env_check", "runtime", config.seed)
        try:
            write_env_check(config, result, result["run_key"])
        except SnapshotError as exc:
            storage_error = exc
    if echo:
        print(format_env_check(result))
    if result["failures"]:
        first = result["failures"][0]
        raise EnvCheckError(first["reason"], first["message"], result) from storage_error
    if storage_error is not None:
        raise storage_error
    return result

"""BL-009 smoke test before any long job: checkpoint load, sampling, oracle scoring and the K ladder (notebook cells 23-24).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import gc
import importlib.metadata
import math
import platform
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import (
    _atomic_write_json, new_run_key, REDACTED, ResolvedConfig, SECRET_KEY_PATTERN, SnapshotError,
    UPSTREAM_PINNED_SHA,
)
from .data_assets import _asset_file, _is_plain_int, AssetError, DATA_MANIFEST, parse_manifest
from .env_check import GIB, RuntimeProbe
from .ram import RAM_SAMPLE_INTERVAL_S, read_ram_state, summarize_ram, track_ram
from .verification import CHECK_NOT_RUN, CheckSkipped, CONSUMER_FILE_NAMES, LEGACY_PATH_MARKERS, RUN_MANIFEST


SMOKE_STAGE = "smoke_test"
SMOKE_FAMILY = "smoke"
SMOKE_METHOD = "pretrained"
SMOKE_SCHEMA_VERSION = 1
SMOKE_FILE_NAME = "smoke_test.json"
SMOKE_TOKEN_MAX = 3
SMOKE_EXPECTED_DEVICE = "cuda:0"
SMOKE_ORACLE_WIDTHS = {"oracle_ft": 3, "oracle_eval": 3, "oracle_atac": 7}
SMOKE_MIB = 1024**2
SMOKE_OUTLIER_FACTOR = 5.0
# Analytic expectations from the BL-009 research (T4 datasheet and the model FLOP count), not measurements.
SMOKE_ANALYTIC_SECONDS_PER_SAMPLE = (0.03, 0.06)
SMOKE_ANALYTIC_STEP_SECONDS_PER_SEQUENCE = (0.0015, 0.003)
SMOKE_PHASES = (
    "preflight",
    "config_compose",
    "checkpoint_load",
    "device_placement",
    "sampling",
    "sample_validity",
    "oracle_load",
    "oracle_outputs",
    "train_step_ladder",
    "report",
)
SMOKE_REASONS = (
    "no_gpu",
    "checkpoint_load",
    "device_placement",
    "sample_invalid",
    "oracle_nonfinite",
    "loss_nonfinite",
    "gpu_oom",
    "precision",
    "not_passed",
)
SMOKE_LEAK_PATTERN = re.compile(r"[A-Za-z]:\\\S*|/(?:home|Users|content|root|tmp|mnt|data)/\S*|\b[A-Za-z][A-Za-z0-9+.-]*://\S*")


def scrub_smoke_text(text: str) -> str:
    """Replace anything shaped like a path or URL so errors and reports never carry one."""
    return SMOKE_LEAK_PATTERN.sub("<redacted>", text)


def scrub_smoke_payload(value: Any, key: Optional[str] = None) -> Any:
    """Redact secret-named keys, paths, and URLs in a nested report."""
    if key is not None and value is not None and SECRET_KEY_PATTERN.search(key):
        return REDACTED
    if isinstance(value, dict):
        return {str(name): scrub_smoke_payload(item, str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub_smoke_payload(item) for item in value]
    if isinstance(value, str):
        return scrub_smoke_text(value)
    return value


class SmokeError(Exception):
    """Smoke-test failure naming the phase and a closed reason. The message never holds a path or URL."""

    def __init__(self, reason: str, phase: str, message: str) -> None:
        if reason not in SMOKE_REASONS:
            raise ValueError(f"unknown smoke reason {reason!r}")
        if phase not in SMOKE_PHASES:
            raise ValueError(f"unknown smoke phase {phase!r}")
        super().__init__(f"{SMOKE_STAGE}/{phase}: {reason}: {scrub_smoke_text(str(message))}")
        self.reason = reason
        self.phase = phase


@dataclass(frozen=True)
class StepTiming:
    k: int
    seconds_median: float
    seconds_all: tuple
    first_call_seconds: Optional[float]
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    loss_finite: bool


def _smoke_numpy() -> Any:
    try:
        import numpy
    except ImportError:
        raise CheckSkipped(CHECK_NOT_RUN, "numpy is not installed; the smoke checks were not run") from None
    return numpy


def check_samples(
    tokens: Any, strings: Optional[Any] = None, *, expected_count: int, expected_length: int
) -> dict:
    """Validate tokens first (shape, integer dtype, 0 to 3), then the detokenized strings when given.

    A leftover mask token (4) or a negative value fails here, before detokenizing, because
    batch_dna_detokenize would raise a bare IndexError for it.
    """
    for name, value in (("expected_count", expected_count), ("expected_length", expected_length)):
        if not _is_plain_int(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    numpy = _smoke_numpy()
    array = numpy.asarray(tokens)
    expected_shape = (expected_count, expected_length)
    if array.shape != expected_shape:
        raise SmokeError("sample_invalid", "sample_validity", f"token shape {tuple(array.shape)} differs from expected {expected_shape}")
    if array.dtype.kind not in "iu":
        raise SmokeError("sample_invalid", "sample_validity", f"token dtype {array.dtype} is not an integer type")
    low, high = int(array.min()), int(array.max())
    if low < 0 or high > SMOKE_TOKEN_MAX:
        raise SmokeError(
            "sample_invalid", "sample_validity", f"token values {low} to {high} lie outside 0 to {SMOKE_TOKEN_MAX} (4 is the mask token)"
        )
    if strings is not None:
        pattern = re.compile("[ACGT]{%d}" % expected_length)
        if not isinstance(strings, (list, tuple)) or len(strings) != expected_count:
            raise SmokeError("sample_invalid", "sample_validity", f"expected {expected_count} detokenized sequences")
        bad = [index for index, item in enumerate(strings) if not isinstance(item, str) or pattern.fullmatch(item) is None]
        if bad:
            raise SmokeError(
                "sample_invalid",
                "sample_validity",
                f"{len(bad)} of {expected_count} sequences do not match [ACGT]{{{expected_length}}}; first at index {bad[0]}",
            )
    return {"count": expected_count, "length": expected_length, "alphabet_ok": strings is not None}


def check_finite(name: str, array: Any, *, expected_shape: tuple) -> dict:
    """Reject NaN, infinity, and a wrong shape in one oracle output, naming the oracle."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    numpy = _smoke_numpy()
    try:
        values = numpy.asarray(array, dtype=numpy.float64)
    except (TypeError, ValueError):
        raise SmokeError("oracle_nonfinite", "oracle_outputs", f"{name} output is not numeric") from None
    if values.shape != tuple(expected_shape):
        raise SmokeError(
            "oracle_nonfinite", "oracle_outputs", f"{name} output shape {tuple(values.shape)} differs from expected {tuple(expected_shape)}"
        )
    bad = int(values.size - numpy.isfinite(values).sum())
    if bad:
        raise SmokeError("oracle_nonfinite", "oracle_outputs", f"{name} output holds {bad} non-finite entries of {values.size}")
    return {"shape": list(values.shape), "finite": True}


def check_parameter_devices(devices: Mapping[str, Any], *, expected: str = SMOKE_EXPECTED_DEVICE) -> None:
    """Every named model must hold parameters on the expected device only (R-07)."""
    for name, found in devices.items():
        observed = sorted(set(found))
        if not observed:
            raise SmokeError("device_placement", "device_placement", f"{name} reports no parameters")
        if observed != [expected]:
            raise SmokeError("device_placement", "device_placement", f"{name} holds parameters on {observed}, expected only {expected}")


def check_step_result(result: Mapping[str, Any], *, k: int) -> None:
    """One measured training step must give a finite loss and gradient norm and float32 parameters and gradients."""
    for label, key in (("loss", "loss"), ("gradient norm", "grad_norm")):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SmokeError("loss_nonfinite", "train_step_ladder", f"{label} is not finite at K={k}")
    for label in ("param_dtypes", "grad_dtypes"):
        found = sorted(set(result.get(label) or []))
        if found != ["float32"]:
            raise SmokeError(
                "precision", "train_step_ladder", f"{label} {found} at K={k}; fp32 is recorded only when every tensor is float32"
            )


def convert_checkpoint_error(error: BaseException) -> SmokeError:
    """Name a checkpoint failure instead of letting a bare KeyError escape from the upstream loader."""
    if isinstance(error, KeyError):
        entry = error.args[0] if error.args else "?"
        return SmokeError(
            "checkpoint_load",
            "checkpoint_load",
            f"checkpoint format lacks the entry {entry!r} that the upstream loader reads; the file is not a Lightning training checkpoint",
        )
    return SmokeError("checkpoint_load", "checkpoint_load", f"{type(error).__name__} while loading the checkpoint")


def median_seconds(run_once: Callable, *, synchronize: Callable, clock: Callable, repeats: int, warmup: int) -> tuple:
    """Return (median seconds, all timed seconds, first warm-up seconds or None).

    Warm-up calls are untimed for the median; the first one is timed (and synchronised) so setup cost can be reported.
    Each timed repeat is bracketed by synchronize so asynchronous GPU work is counted.
    """
    if not _is_plain_int(repeats) or repeats < 1:
        raise ValueError(f"repeats must be an integer of at least 1, got {repeats!r}")
    if not _is_plain_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
    first_call = None
    for index in range(warmup):
        started = clock()
        run_once()
        synchronize()
        if index == 0:
            first_call = clock() - started
    timed = []
    for _ in range(repeats):
        synchronize()
        started = clock()
        run_once()
        synchronize()
        timed.append(clock() - started)
    for value in timed + ([] if first_call is None else [first_call]):
        if not math.isfinite(value) or value < 0:
            raise ValueError("the clock produced an invalid duration")
    return statistics.median(timed), tuple(timed), first_call


def smoke_ladder(k_ladder: Any, training_k: int) -> tuple:
    """Ascending K values below the requested K, then the requested K itself, so the training default is always tried."""
    return tuple([k for k in k_ladder if k < training_k] + [training_k])


def _ladder_entry(timing: StepTiming) -> dict:
    return {
        "k": timing.k,
        "status": "ok",
        "seconds_median": timing.seconds_median,
        "seconds_all": list(timing.seconds_all),
        "first_call_seconds": timing.first_call_seconds,
        "peak_allocated_bytes": timing.peak_allocated_bytes,
        "peak_reserved_bytes": timing.peak_reserved_bytes,
    }


def run_k_ladder(ladder: Any, run_step: Callable, *, oom_error: Any, cleanup: Callable, reset_peak: Callable) -> dict:
    """Ascend through K, stop at the first out-of-memory, and select the largest K that completed.

    An out-of-memory at the first K raises gpu_oom. A later one is a recorded finding, not a failure.
    """
    ks = list(ladder)
    if not ks or any(not _is_plain_int(k) or k < 1 for k in ks) or any(later <= earlier for earlier, later in zip(ks, ks[1:])):
        raise ValueError("ladder must be a non-empty, strictly ascending list of positive integers")
    entries, completed, oom_at = [], [], None
    for k in ks:
        reset_peak()
        ran_out = False
        try:
            timing = run_step(k)
        except oom_error:
            ran_out = True
        if ran_out:
            # Cleanup runs outside the except block so the failed frame's tensors are no longer referenced.
            cleanup()
            if not completed:
                raise SmokeError("gpu_oom", "train_step_ladder", f"the first K={k} ran out of GPU memory")
            entries.append({"k": k, "status": "oom"})
            oom_at = k
            break
        completed.append(timing)
        entries.append(_ladder_entry(timing))
    slope = None
    if len(completed) >= 2:
        before, after = completed[-2], completed[-1]
        span = after.k - before.k
        slope = {
            "from_k": before.k,
            "to_k": after.k,
            "seconds_per_sequence": (after.seconds_median - before.seconds_median) / span,
            "peak_allocated_bytes_per_sequence": (after.peak_allocated_bytes - before.peak_allocated_bytes) / span,
        }
    return {
        "ladder": entries,
        "selected": completed[-1],
        "oom_at_k": oom_at,
        "largest_k_requested": ks[-1],
        "slope": slope,
    }


def _measurement(report: Mapping[str, Any], path: tuple, *, allow_zero: bool = False) -> float:
    node: Any = report
    for part in path:
        if not isinstance(node, Mapping) or part not in node:
            raise SmokeError("not_passed", "report", f"the report lacks {'.'.join(path)}")
        node = node[part]
    if isinstance(node, bool) or not isinstance(node, (int, float)) or not math.isfinite(node) or node < 0 or (node == 0 and not allow_zero):
        raise SmokeError("not_passed", "report", f"{'.'.join(path)} is not a usable measurement")
    return float(node)


def to_measured_overrides(report: Mapping[str, Any]) -> dict:
    """Map a passing report to Settings.measured overrides plus the K they were measured at.

    drive_sync_seconds is left out on purpose (BL-014). BL-010 recomputes optimizer_steps for selected_k.
    """
    if not isinstance(report, Mapping) or report.get("status") != "pass":
        raise SmokeError("not_passed", "report", "only a passing smoke report can set measured values")
    measured = {
        "seconds_per_training_step": _measurement(report, ("train", "selected", "seconds_median")),
        "seconds_per_sample": _measurement(report, ("sampling", "seconds_per_sample")),
        "seconds_per_label": _measurement(report, ("oracle", "seconds_per_label_upstream_path")),
        "setup_seconds": _measurement(report, ("setup_seconds",), allow_zero=True),
    }
    selected_k = int(_measurement(report, ("train", "selected", "k")))
    return {"overrides": {"measured": measured}, "selected_k": selected_k}


def smoke_tracking_record(report: Mapping[str, Any]) -> dict:
    """Describe the one smoke run for the BL-012 logger: name, tags, parameters, metrics, and the artifact to attach."""
    sampling = report.get("sampling") or {}
    selected = (report.get("train") or {}).get("selected") or {}
    gpu = report.get("gpu") or {}
    pins = report.get("pins") or {}
    tags = {"family": SMOKE_FAMILY, "status": report.get("status"), "method": SMOKE_METHOD, "stage": SMOKE_STAGE}
    failure = report.get("failure")
    if failure:
        tags["failed_phase"] = failure.get("phase")
    params = {
        "stage": SMOKE_STAGE,
        "seed": report.get("seed"),
        "selected_k": selected.get("k"),
        "precision": report.get("precision"),
        "batch_size": sampling.get("batch_size"),
        "diffusion_steps": sampling.get("diffusion_steps"),
        "upstream_sha": pins.get("upstream_sha"),
        "pretrained_sha256": pins.get("pretrained_sha256"),
    }
    candidates = (
        ("seconds_per_sample", sampling.get("seconds_per_sample")),
        ("seconds_per_training_step", selected.get("seconds_median")),
        ("peak_gpu_memory_bytes", gpu.get("peak_allocated_bytes")),
        ("runtime_seconds", report.get("runtime_seconds")),
    )
    return {
        "run_name": report["run_name"],
        "tags": tags,
        "params": {name: value for name, value in params.items() if value is not None},
        "metrics": {name: value for name, value in candidates if value is not None},
        "context": {"runtime": report.get("runtime"), "gpu_name": gpu.get("name")},
        "artifact_names": [SMOKE_FILE_NAME],
    }


def _smoke_outliers(report: Mapping[str, Any]) -> list:
    """Flag live values more than about 5 times outside the analytic ranges."""
    notes = []
    sampling = report.get("sampling") or {}
    selected = (report.get("train") or {}).get("selected") or {}
    checks = (
        ("seconds per sample", sampling.get("seconds_per_sample"), SMOKE_ANALYTIC_SECONDS_PER_SAMPLE),
        (
            "seconds per training-step sequence",
            None if not selected else selected["seconds_median"] / selected["k"],
            SMOKE_ANALYTIC_STEP_SECONDS_PER_SEQUENCE,
        ),
    )
    for label, value, (low, high) in checks:
        if value is None:
            continue
        if value > high * SMOKE_OUTLIER_FACTOR:
            notes.append(f"{label} {value:.4g} is far above the analytic range: check that the model sits on the GPU")
        elif value < low / SMOKE_OUTLIER_FACTOR:
            notes.append(f"{label} {value:.4g} is far below the analytic range: check for an unsynchronised timer")
    return notes


def format_smoke_report(report: Mapping[str, Any]) -> str:
    """Render the phase table and the five headline numbers, each with its unit and batch size."""
    lines = [f"smoke_test [{report['status']}] run {report['run_name']} (seed {report['seed']})"]
    lines.append(f"  {'phase':<18} {'status':<8} {'seconds':>9} {'peak GPU MiB':>13}")
    for name in SMOKE_PHASES:
        phase = report["phases"][name]
        seconds = "n/a" if phase.get("seconds") is None else f"{phase['seconds']:.2f}"
        peak = "n/a" if phase.get("peak_allocated_bytes") is None else f"{phase['peak_allocated_bytes'] / SMOKE_MIB:.0f}"
        lines.append(f"  {name:<18} {phase['status']:<8} {seconds:>9} {peak:>13}")
    sampling = report.get("sampling")
    if sampling and sampling.get("seconds_per_sample") is not None:
        lines.append(
            f"  seconds per sample: {sampling['seconds_per_sample']:.4f} s "
            f"(batch {sampling['batch_size']}, {sampling['diffusion_steps']} diffusion steps)"
        )
    train = report.get("train")
    if train and train.get("selected"):
        selected = train["selected"]
        status = "all K fit" if train["oom_at_k"] is None else f"out of memory at K={train['oom_at_k']}"
        lines.append(
            f"  seconds per training step: {selected['seconds_median']:.3f} s "
            f"(K={selected['k']} sequences per step; requested K={train['requested_k']}: {status})"
        )
        lines.append(
            f"  peak GPU memory at that K: allocator {selected['peak_allocated_bytes'] / SMOKE_MIB:.0f} MiB, "
            f"reserved {selected['peak_reserved_bytes'] / SMOKE_MIB:.0f} MiB"
        )
    gpu = report.get("gpu") or {}
    if gpu.get("peak_allocated_bytes") is not None:
        lines.append(
            f"  peak GPU memory, whole run: allocator {gpu['peak_allocated_bytes'] / SMOKE_MIB:.0f} MiB, "
            f"reserved {gpu['peak_reserved_bytes'] / SMOKE_MIB:.0f} MiB; nvidia-smi also counts the CUDA context"
        )
    devices = report.get("parameter_devices")
    if devices:
        lines.append(f"  parameter device: {', '.join(f'{name}={found}' for name, found in devices['after'].items())}")
    if report.get("precision"):
        lines.append(f"  precision: {report['precision']} (observed from parameter and gradient dtypes)")
    for name in SMOKE_PHASES:
        phase = report["phases"][name]
        if phase["status"] == "not_run":
            lines.append(f"  NOT RUN {name}: {phase.get('reason')}")
    lines.extend(f"  WARN {note}" for note in _smoke_outliers(report))
    if report.get("failure"):
        lines.append(f"  FAIL {report['failure']['phase']}: {report['failure']['message']}")
    return "\n".join(lines)


SMOKE_CLONE_FILES = ("diffusion_gosai_update.py", "sdpo_gosai.py", "oracle.py", "dataloader_gosai.py", "utils.py")
SMOKE_CONFIG_NAME = "config_sdpo_gosai"
SMOKE_BATCH_SOURCE = "first K rows of the training file; all-ones attention mask; float64 classes as upstream"
SMOKE_VERSION_PACKAGES = ("torch", "lightning", "hydra-core", "omegaconf", "pandas", "numpy", "grelu")


def check_patch_state(clone_dir: Path) -> list:
    """Return what blocks the smoke test: a missing BL-004 clone or a BL-005 patch that is not applied yet."""
    clone = Path(clone_dir)
    if not clone.is_dir():
        return ["the upstream clone folder is absent (BL-004)"]
    problems = [f"{name} is missing from the clone (BL-004)" for name in SMOKE_CLONE_FILES if not (clone / name).is_file()]
    for name in CONSUMER_FILE_NAMES:
        path = clone / name
        if path.is_file() and LEGACY_PATH_MARKERS[0] in path.read_text(encoding="utf-8", errors="replace"):
            problems.append(f"{name} still holds the legacy data root (BL-005)")
    return problems


class UpstreamBackend:
    """The real upstream path on the GPU. Every torch, hydra, lightning, and grelu import is lazy.

    The runner talks only to this interface, so tests substitute a fake. Nothing here is covered by the
    GPU-free checks; B9-LIVE is the evidence for this class.
    """

    def __init__(self, clone_dir: Path, asset_paths: Mapping[str, Path], *, import_module: Callable = importlib.import_module) -> None:
        self.clone_dir = Path(clone_dir)
        self.asset_paths = dict(asset_paths)
        self._import = import_module
        self._modules: dict = {}
        self.config: Any = None
        self.model: Any = None
        self.ref_model: Any = None
        self.optimizer: Any = None

    def _torch(self) -> Any:
        return self._import("torch")

    def _upstream(self, name: str) -> Any:
        if name not in self._modules:
            clone = str(self.clone_dir)
            if clone not in sys.path:
                sys.path.insert(0, clone)
            self._modules[name] = self._import(name)
        return self._modules[name]

    @property
    def oom_error(self) -> Any:
        return self._torch().cuda.OutOfMemoryError

    def check_clone(self) -> None:
        problems = check_patch_state(self.clone_dir)
        if problems:
            raise AssetError("missing", self.clone_dir.name, "; ".join(problems))

    def gpu_info(self) -> dict:
        try:
            torch = self._torch()
        except ImportError:
            return {"available": False, "detail": "torch is not installed"}
        if not torch.cuda.is_available():
            return {"available": False, "detail": "CUDA is not available in this runtime"}
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }

    def versions(self) -> dict:
        found = {}
        for name in SMOKE_VERSION_PACKAGES:
            try:
                found[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                found[name] = None
        torch = self._torch()
        found["cuda"] = getattr(torch.version, "cuda", None)
        return found

    def reset_gpu(self) -> None:
        torch = self._torch()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def reset_peak(self) -> None:
        self._torch().cuda.reset_peak_memory_stats()

    def peak_allocated(self) -> int:
        return int(self._torch().cuda.max_memory_allocated())

    def peak_reserved(self) -> int:
        return int(self._torch().cuda.max_memory_reserved())

    def synchronize(self) -> None:
        self._torch().cuda.synchronize()

    def cleanup(self) -> None:
        gc.collect()
        self._torch().cuda.empty_cache()

    def compose_config(self) -> None:
        """Compose the upstream configuration from an absolute folder; Hydra is cleared first so reruns work."""
        hydra = self._import("hydra")
        global_hydra = self._import("hydra.core.global_hydra").GlobalHydra
        self._upstream("utils")  # puts the clone on sys.path before Hydra reads its configuration folder
        global_hydra.instance().clear()
        with hydra.initialize_config_dir(config_dir=str(self.clone_dir / "configs_gosai"), version_base=None):
            self.config = hydra.compose(config_name=SMOKE_CONFIG_NAME)

    def seed(self, seed: int) -> None:
        self._upstream("utils").set_seed(seed, use_cuda=True)

    def load_models(self, beta: float) -> None:
        sdpo = self._upstream("sdpo_gosai")
        checkpoint = str(self.asset_paths["pretrained"])
        try:
            self.ref_model = sdpo.DiffusionSDPO.load_from_checkpoint(checkpoint, config=self.config, beta=1.0, generator="rkl")
            self.model = sdpo.DiffusionSDPO.load_from_checkpoint(checkpoint, config=self.config, beta=beta)
        except SmokeError:
            raise
        except Exception as exc:
            raise convert_checkpoint_error(exc) from None

    def parameter_devices(self) -> dict:
        return {
            name: sorted({str(parameter.device) for parameter in model.parameters()})
            for name, model in (("model", self.model), ("ref_model", self.ref_model))
        }

    def place_models(self) -> dict:
        """Move the reference model to CUDA as upstream does, and the trained model only when it is not there yet."""

        def on_cuda(model: Any) -> bool:
            return all(str(parameter.device).startswith("cuda") for parameter in model.parameters())

        moved = {"ref_model_moved_by_notebook": not on_cuda(self.ref_model), "model_moved_by_notebook": not on_cuda(self.model)}
        if moved["ref_model_moved_by_notebook"]:
            self.ref_model.to("cuda")
        if moved["model_moved_by_notebook"]:
            self.model.to("cuda")
        self.ref_model.eval()
        self.model.eval()
        self.model.set_ref_model(self.ref_model)
        return moved

    def sample(self, *, num_steps: int, batch: int) -> Any:
        # eval_sp_size and num_steps are always passed: omitting eval_sp_size reads an unresolved interpolation.
        tokens = self.model._sample(eval_sp_size=batch, num_steps=num_steps)
        return tokens.detach().cpu().numpy()

    def detokenize(self, tokens: Any) -> list:
        return list(self._upstream("dataloader_gosai").batch_dna_detokenize(tokens))

    def load_oracle(self, name: str) -> tuple:
        """Load one oracle and return (handle, load seconds, GPU bytes added, parameter devices)."""
        torch = self._torch()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        started = time.perf_counter()
        if name == "oracle_atac":
            lightning_model = self._import("grelu.lightning").LightningModel
            handle = lightning_model.load_from_checkpoint(str(self.asset_paths["atac_oracle"]), map_location="cuda")
        else:
            handle = self._upstream("oracle").get_gosai_oracle(mode={"oracle_ft": "train", "oracle_eval": "eval"}[name])
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        devices = sorted({str(parameter.device) for parameter in handle.parameters()})
        return handle, seconds, int(torch.cuda.memory_allocated() - before), devices

    def predict(self, name: str, handle: Any, strings: list) -> Any:
        oracle = self._upstream("oracle")
        if name == "oracle_atac":
            return oracle.cal_atac_pred_new(strings, model=handle)
        return oracle.cal_gosai_pred_new(strings, model=handle)

    def build_optimizer(self, learning_rate: float) -> None:
        self.optimizer = self._torch().optim.AdamW(
            self.model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
        )

    def prepare_batch(self, k: int) -> dict:
        torch = self._torch()
        pandas = self._import("pandas")
        frame = pandas.read_csv(self.asset_paths["train_data"], nrows=k)
        if len(frame) != k:
            raise ValueError(f"the training file holds {len(frame)} rows, fewer than K={k}")
        device = torch.device("cuda")
        seqs = torch.tensor(self._upstream("dataloader_gosai").batch_dna_tokenize(frame["seq"].tolist()))
        clss = torch.tensor(frame[["hepg2", "k562", "sknsh"]].to_numpy())
        return {
            "seqs": seqs.to(device),
            "clss": clss.to(device),
            "attention_mask": torch.ones(seqs.shape[0], seqs.shape[1]).to(device),
        }

    def train_once(self, batch: dict) -> dict:
        """The loop body of upstream finetune_sdpo.py: zero grad, training_step, backward, clip, optimizer step."""
        torch = self._torch()
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.model.training_step(batch, 0)
        loss.backward()
        clip = float(self.config.trainer.gradient_clip_val)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=clip if clip > 0.0 else float("inf"))
        self.optimizer.step()

        def dtype_name(tensor: Any) -> str:
            return str(tensor.dtype).replace("torch.", "")

        return {
            "loss": float(loss.item()),
            "grad_norm": float(norm.item()),
            "loss_dtype": dtype_name(loss),
            "param_dtypes": sorted({dtype_name(parameter) for parameter in self.model.parameters()}),
            "grad_dtypes": sorted({dtype_name(parameter.grad) for parameter in self.model.parameters() if parameter.grad is not None}),
        }


def _new_smoke_report(run_key: str, seed: int, pins: dict) -> dict:
    return {
        "schema_version": SMOKE_SCHEMA_VERSION,
        "stage": SMOKE_STAGE,
        "family": SMOKE_FAMILY,
        "method": SMOKE_METHOD,
        "run_key": run_key,
        "run_name": f"{SMOKE_FAMILY}-{SMOKE_METHOD}-seed{seed}",
        "seed": seed,
        "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": None,
        "precision": None,
        "pins": pins,
        "runtime": {"python_version": platform.python_version(), "packages": {}},
        "phases": {
            name: {"status": "not_run", "reason": "not reached", "seconds": None, "peak_allocated_bytes": None}
            for name in SMOKE_PHASES
        },
        "gpu": None,
        "checkpoint": None,
        "parameter_devices": None,
        "placement": None,
        "sampling": None,
        "oracle": None,
        "train": None,
        "ram": None,
        "setup_seconds": None,
        "failure": None,
    }


def run_smoke_test(
    config: ResolvedConfig,
    *,
    probe: Optional[RuntimeProbe] = None,
    clone_dir: Optional[Path] = None,
    data_root: Optional[Path] = None,
    backend: Optional[Any] = None,
    read_state: Optional[Callable] = None,
    clock: Callable = time.perf_counter,
    require_experiment_name: bool = True,
) -> dict:
    """Run the ten smoke phases, write smoke_test.json, and return the report.

    A failure names its phase, keeps a partial report with status failed, and re-raises with the report
    attached as .smoke_report. No tracking-store call happens here; the caller logs the returned report.
    """
    settings, smoke = config.settings, config.settings.smoke
    if require_experiment_name:
        experiment_name = config.experiment_name  # raises DecisionUnresolvedError before any GPU time is spent
    else:
        experiment_name = None
    seed = config.stage_seeds[SMOKE_STAGE]
    root = config.path("data_root") if data_root is None else Path(data_root)
    clone = config.path("clone") if clone_dir is None else Path(clone_dir)
    manifest = parse_manifest(DATA_MANIFEST)
    assets = {item.role: item for item in manifest.assets}
    paths = {role: _asset_file(root, item.rel_path) for role, item in assets.items()}
    if backend is None:
        backend = UpstreamBackend(clone, paths)
    count = settings.sampling.smoke_sample_count
    steps = settings.sampling.diffusion_steps
    length = manifest.sequence_length
    ladder = smoke_ladder(smoke.k_ladder, settings.training.k)
    ceiling_bytes = settings.data_assets.ram_ceiling_gib * GIB
    minimum_ram_bytes = settings.env_check.min_free_ram_gib * GIB
    reader = (lambda: read_ram_state(probe)) if read_state is None else read_state

    run_key = new_run_key(SMOKE_STAGE, SMOKE_METHOD, seed)
    run_dir = config.snapshot_path(run_key).parent
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise SnapshotError(f"could not create run directory for '{run_key}': {exc}") from exc
    entry = {"run_key": run_key, "kind": SMOKE_STAGE, "status": "started"}
    RUN_MANIFEST.append(entry)
    report_path = run_dir / SMOKE_FILE_NAME
    report = _new_smoke_report(
        run_key,
        seed,
        {
            "upstream_sha": UPSTREAM_PINNED_SHA,
            "pretrained_sha256": assets["pretrained"].sha256,
            "experiment_name": experiment_name,
        },
    )
    state = {"phase": "preflight", "tracker": None}
    whole = {"allocated": 0, "reserved": 0}
    started_run = clock()

    def fold_and_reset() -> None:
        whole["allocated"] = max(whole["allocated"], backend.peak_allocated())
        whole["reserved"] = max(whole["reserved"], backend.peak_reserved())
        backend.reset_peak()

    @contextlib.contextmanager
    def phase(name: str) -> Iterator[None]:
        state["phase"] = name
        record = report["phases"][name]
        began = clock()
        try:
            yield
        except BaseException:
            record["status"] = "fail"
            record["reason"] = None
            record["seconds"] = round((record["seconds"] or 0.0) + clock() - began, 4)
            raise
        record["status"], record["reason"] = "pass", None
        record["seconds"] = round((record["seconds"] or 0.0) + clock() - began, 4)
        record["peak_allocated_bytes"] = max(record["peak_allocated_bytes"] or 0, backend.peak_allocated())
        fold_and_reset()

    try:
        with phase("preflight"):
            gpu = backend.gpu_info()
            if not gpu["available"]:
                raise SmokeError("no_gpu", "preflight", gpu["detail"])
            backend.check_clone()
            backend.reset_gpu()
            free_bytes = backend.gpu_info()["free_bytes"]
            report["gpu"] = {"name": gpu["name"], "total_bytes": gpu["total_bytes"], "free_bytes_before": free_bytes}
            report["runtime"]["packages"] = backend.versions()
            _total, available, _rss, _source = reader()
            if available < minimum_ram_bytes:
                raise AssetError(
                    "ram_budget",
                    SMOKE_STAGE,
                    f"available RAM {available / GIB:.2f} GiB is below the required {minimum_ram_bytes / GIB:.2f} GiB",
                    stage=SMOKE_STAGE,
                )
            for role in ("pretrained", "train_data", "oracle_ft", "oracle_eval", "atac_oracle"):
                if not paths[role].is_file():
                    raise AssetError("missing", assets[role].rel_path, "file not found under the data root")

        with track_ram(SMOKE_STAGE, ceiling_bytes=ceiling_bytes, read_state=reader) as tracker:
            state["tracker"] = tracker
            with phase("config_compose"):
                backend.compose_config()
                backend.seed(seed)

            with phase("checkpoint_load"):
                began = clock()
                backend.load_models(settings.training.beta)
                report["checkpoint"] = {
                    "loaded": True,
                    "sha256": assets["pretrained"].sha256,
                    "load_seconds": round(clock() - began, 4),
                }

            with phase("device_placement"):
                before = backend.parameter_devices()
                report["placement"] = backend.place_models()
                after = backend.parameter_devices()
                report["parameter_devices"] = {"before_placement": before, "after": after}
                check_parameter_devices(after)

            with phase("sampling"):
                began = clock()
                backend.sample(num_steps=smoke.sample_warmup_steps, batch=count)
                backend.synchronize()
                sample_first_call = clock() - began
                drawn = {}

                def sample_full() -> None:
                    drawn["tokens"] = backend.sample(num_steps=steps, batch=count)

                seconds_batch, _timed, _first = median_seconds(
                    sample_full, synchronize=backend.synchronize, clock=clock, repeats=1, warmup=0
                )
                report["sampling"] = {
                    "batch_size": count,
                    "diffusion_steps": steps,
                    "warmup_steps": smoke.sample_warmup_steps,
                    "first_call_seconds": round(sample_first_call, 4),
                    "seconds_batch": round(seconds_batch, 6),
                    "seconds_per_sample": round(seconds_batch / count, 6),
                    "count": None,
                    "length": None,
                    "alphabet_ok": False,
                }

            with phase("sample_validity"):
                check_samples(drawn["tokens"], expected_count=count, expected_length=length)
                strings = backend.detokenize(drawn["tokens"])
                report["sampling"].update(check_samples(drawn["tokens"], strings, expected_count=count, expected_length=length))
                drawn.clear()

            oracle_report = {
                "batch_size": count,
                "finite": False,
                "load_seconds": {},
                "infer_seconds_per_batch": {},
                "gpu_delta_bytes": {},
                "shapes": {},
            }
            report["oracle"] = oracle_report
            for name, width in SMOKE_ORACLE_WIDTHS.items():
                with phase("oracle_load"):
                    handle, load_seconds, gpu_delta, devices = backend.load_oracle(name)
                    oracle_report["load_seconds"][name] = round(load_seconds, 4)
                    oracle_report["gpu_delta_bytes"][name] = gpu_delta
                    check_parameter_devices({name: devices})
                with phase("oracle_outputs"):
                    predicted = {}

                    def predict_once() -> None:
                        predicted["values"] = backend.predict(name, handle, strings)

                    infer, _timed, _first = median_seconds(
                        predict_once,
                        synchronize=backend.synchronize,
                        clock=clock,
                        repeats=smoke.timing_repeats,
                        warmup=smoke.warmup_repeats,
                    )
                    oracle_report["infer_seconds_per_batch"][name] = round(infer, 6)
                    oracle_report["shapes"][name] = check_finite(name, predicted["values"], expected_shape=(count, width))["shape"]
                handle = None
                predicted.clear()
                backend.cleanup()
            oracle_report["finite"] = True
            infer_ft = oracle_report["infer_seconds_per_batch"]["oracle_ft"]
            oracle_report["seconds_per_label_upstream_path"] = round((oracle_report["load_seconds"]["oracle_ft"] + infer_ft) / count, 6)
            oracle_report["seconds_per_label_preloaded"] = round(infer_ft / count, 6)

            with phase("train_step_ladder"):
                backend.build_optimizer(settings.training.learning_rate)
                observed = {}

                def run_step(k: int) -> StepTiming:
                    batch = backend.prepare_batch(k)
                    last = {}

                    def once() -> None:
                        last["result"] = backend.train_once(batch)
                        check_step_result(last["result"], k=k)

                    median, timed, first_call = median_seconds(
                        once,
                        synchronize=backend.synchronize,
                        clock=clock,
                        repeats=smoke.timing_repeats,
                        warmup=smoke.warmup_repeats,
                    )
                    observed.update(last["result"])
                    return StepTiming(
                        k,
                        round(median, 6),
                        tuple(round(value, 6) for value in timed),
                        None if first_call is None else round(first_call, 6),
                        backend.peak_allocated(),
                        backend.peak_reserved(),
                        True,
                    )

                outcome = run_k_ladder(
                    ladder, run_step, oom_error=backend.oom_error, cleanup=backend.cleanup, reset_peak=fold_and_reset
                )
                selected = outcome["selected"]
                report["precision"] = "fp32"
                report["train"] = {
                    "requested_k": settings.training.k,
                    "k_ladder": list(ladder),
                    "ladder": outcome["ladder"],
                    "selected": _ladder_entry(selected),
                    "oom_at_k": outcome["oom_at_k"],
                    "slope": outcome["slope"],
                    "timing_repeats": smoke.timing_repeats,
                    "warmup_repeats": smoke.warmup_repeats,
                    "observed": {key: observed.get(key) for key in ("loss_dtype", "param_dtypes", "grad_dtypes")},
                    "batch_source": SMOKE_BATCH_SOURCE,
                }

        with phase("report"):
            setup_parts = {
                "checkpoint_load_seconds": report["checkpoint"]["load_seconds"],
                "sampling_first_call_seconds": report["sampling"]["first_call_seconds"],
                "train_first_call_seconds": selected.first_call_seconds or 0.0,
            }
            report["setup_seconds"] = round(sum(setup_parts.values()), 4)
            report["setup_parts"] = setup_parts
            summary = summarize_ram(
                tracker.samples,
                ceiling_bytes=ceiling_bytes,
                total_bytes=tracker.total_bytes,
                source=tracker.source,
                interval_s=RAM_SAMPLE_INTERVAL_S,
            )
            report["ram"] = {
                key: summary[key]
                for key in ("ceiling_gib", "headroom_gib", "max_rss_bytes", "retained_rss_bytes", "peak", "baseline", "status")
            }
            fold_and_reset()
            report["gpu"].update(
                peak_allocated_bytes=whole["allocated"],
                peak_reserved_bytes=whole["reserved"],
                free_bytes_after=backend.gpu_info()["free_bytes"],
            )
        report["status"] = "pass"
        report["runtime_seconds"] = round(clock() - started_run, 4)
        _atomic_write_json(report_path, scrub_smoke_payload(report))
    except Exception as exc:
        known = isinstance(exc, (SmokeError, AssetError))
        failed_phase = state["phase"]
        report["status"] = "failed"
        report["runtime_seconds"] = round(clock() - started_run, 4)
        report["failure"] = {
            "phase": failed_phase,
            "reason": exc.reason if known else "unexpected_error",
            "message": scrub_smoke_text(str(exc)) if known else f"{type(exc).__name__} during {failed_phase}",
        }
        tracker = state["tracker"]
        if tracker is not None and tracker.samples:
            summary = summarize_ram(
                tracker.samples,
                ceiling_bytes=ceiling_bytes,
                total_bytes=tracker.total_bytes,
                source=tracker.source,
                interval_s=RAM_SAMPLE_INTERVAL_S,
            )
            report["ram"] = {key: summary[key] for key in ("ceiling_gib", "headroom_gib", "peak", "status")}
        entry["status"] = "failed"
        try:
            _atomic_write_json(report_path, scrub_smoke_payload(report))
        except SnapshotError as storage_error:
            print(f"WARNING: could not store the failed smoke report: {storage_error}")
        try:
            exc.smoke_report = report
        except AttributeError:
            pass
        raise
    entry["status"] = "completed"
    return report

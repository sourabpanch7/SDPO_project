"""BL-008 RAM tracking while the dataset loads (notebook cell 20).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import _thread
import contextlib
import functools
import gc
import importlib.metadata
import math
import platform
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from .config import _atomic_write_json, ResolvedConfig, sanitize_value, SnapshotError
from .data_assets import _asset_file, _is_plain_int, ASSET_STAGE, AssetError, DATA_MANIFEST, parse_manifest
from .env_check import _read_ram, EnvCheckError, GIB, RuntimeProbe
from .verification import CHECK_NOT_RUN, CheckSkipped


RAM_SAMPLE_INTERVAL_S = 0.1
RAM_LOG_MAX_POINTS = 200
RAM_LOG_SCHEMA_VERSION = 1
RAM_LOG_FILE_NAME = "ram_log.json"
RAM_STAGE_LOAD = "dataset_load"
RAM_LOAD_NAME = "GosaiDataset"
RAM_TRAIN_FILE_NAME = "gosai_all.csv"
RAM_THREAD_JOIN_S = 5.0
RAM_VARIANT_UPSTREAM = "upstream_class"
RAM_VARIANT_PINNED = "pinned_statements"
DNA_ALPHABET = {"A": 0, "C": 1, "G": 2, "T": 3}
RAM_LOAD_COLUMNS = ("seq", "hepg2", "k562", "sknsh")


@dataclass(frozen=True)
class RamSample:
    t_s: float
    rss_bytes: int  # -1 when the process figure is unavailable
    used_bytes: int  # system total minus available


def _positive_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _ram_gib(value: Optional[int]) -> str:
    return "n/a" if value is None or value < 0 else f"{value / GIB:.2f} GiB"


def _proc_status_bytes(field_name: str) -> Optional[int]:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(field_name + ":"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def read_ram_state(probe: Optional[RuntimeProbe] = None) -> tuple:
    """Return total, available, process RSS, and the source. RSS is -1 when it cannot be read.

    Total and available come from the BL-002 reader, so ram_unavailable still propagates.
    """
    probe = RuntimeProbe() if probe is None else probe
    total, available, source = _read_ram(probe)
    try:
        rss = int(probe.load_psutil().Process().memory_info().rss)
    except (ImportError, AttributeError, OSError):
        rss = _proc_status_bytes("VmRSS")
        rss = -1 if rss is None else rss
    return total, available, rss, source


def read_peak_rss(probe: Optional[RuntimeProbe] = None) -> Optional[int]:
    """Process-lifetime peak RSS. Sampling can miss a peak inside one long C call, so this is a cross-check."""
    probe = RuntimeProbe() if probe is None else probe
    try:
        peak = getattr(probe.load_psutil().Process().memory_info(), "peak_wset", None)
        if peak is not None:
            return int(peak)
    except (ImportError, AttributeError, OSError):
        pass
    return _proc_status_bytes("VmHWM")


class RamTracker:
    """Samples gathered by track_ram. breach_used_bytes is the first system reading at or above the ceiling."""

    def __init__(self, stage: str, ceiling_bytes: float, interval_s: float) -> None:
        self.stage = stage
        self.ceiling_bytes = ceiling_bytes
        self.interval_s = interval_s
        self.samples: list = []
        self.breach_used_bytes: Optional[int] = None
        self.sampler_error: Optional[BaseException] = None
        self.total_bytes = 0
        self.source = ""

    def take(self, read_state: Callable, started: float) -> bool:
        """Record one sample; return True when it is the first one at or above the ceiling."""
        total, available, rss, source = read_state()
        used = int(total) - int(available)
        self.samples.append(RamSample(time.monotonic() - started, int(rss), used))
        self.total_bytes, self.source = int(total), source
        if used >= self.ceiling_bytes and self.breach_used_bytes is None:
            self.breach_used_bytes = used
            return True
        return False

    def peak_used_bytes(self) -> int:
        return max(sample.used_bytes for sample in self.samples)


def _breach_error(tracker: RamTracker) -> AssetError:
    peak, ceiling = tracker.peak_used_bytes() / GIB, tracker.ceiling_bytes / GIB
    return AssetError(
        "ram_budget", tracker.stage, f"system RAM reached {peak:.2f} GiB, ceiling {ceiling:.2f} GiB", stage=tracker.stage
    )


@contextlib.contextmanager
def track_ram(
    stage: str,
    *,
    ceiling_bytes: float,
    read_state: Callable,
    interval_s: float = RAM_SAMPLE_INTERVAL_S,
    interrupt: bool = True,
):
    """Sample RAM on a daemon thread around a block and raise ram_budget naming the stage on a breach.

    One sample is taken at entry and one at exit, so a load shorter than the interval still logs two
    points. The exit check is the guarantee: the in-flight interrupt cannot stop a single long C call,
    and a kernel OOM kill cannot be caught in Python. A real exception from the block propagates unchanged.
    """
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a non-empty string")
    _positive_number("interval_s", interval_s)
    _positive_number("ceiling_bytes", ceiling_bytes)
    tracker = RamTracker(stage, ceiling_bytes, interval_s)
    started = time.monotonic()
    if tracker.take(read_state, started):
        raise _breach_error(tracker)
    stop = threading.Event()

    def sample_until_stopped() -> None:
        while not stop.wait(interval_s):
            try:
                breached = tracker.take(read_state, started)
            except Exception as exc:
                tracker.sampler_error = exc
                return
            if breached and interrupt:
                if not stop.is_set():
                    _thread.interrupt_main()
                return

    thread = threading.Thread(target=sample_until_stopped, name="ram-sampler", daemon=True)
    thread.start()
    block_failed = False
    try:
        yield tracker
    except KeyboardInterrupt:
        if tracker.breach_used_bytes is None:
            block_failed = True
            raise
    except BaseException:
        block_failed = True
        raise
    finally:
        stop.set()
        try:
            thread.join(RAM_THREAD_JOIN_S)
        except KeyboardInterrupt:
            if tracker.breach_used_bytes is None:
                raise
            thread.join(RAM_THREAD_JOIN_S)
        if thread.is_alive():
            raise RuntimeError(f"RAM sampler for stage {stage} did not stop")
        try:
            tracker.take(read_state, started)
        except Exception:
            if not block_failed:
                raise
    if tracker.breach_used_bytes is not None:
        raise _breach_error(tracker)


def summarize_ram(
    samples: list,
    *,
    ceiling_bytes: float,
    total_bytes: int,
    source: str,
    interval_s: float,
    max_points: int = RAM_LOG_MAX_POINTS,
) -> dict:
    """Reduce samples to baseline, peak, retained RSS, and headroom, and downsample them for storage."""
    for name, value in (("ceiling_bytes", ceiling_bytes), ("total_bytes", total_bytes), ("interval_s", interval_s)):
        _positive_number(name, value)
    if not samples:
        raise ValueError("at least one RAM sample is required")
    if not _is_plain_int(max_points) or max_points < 4:
        raise ValueError("max_points must be an integer of at least 4")
    for sample in samples:
        if not math.isfinite(sample.t_s) or sample.t_s < 0 or sample.used_bytes < 0 or sample.rss_bytes < -1:
            raise ValueError("RAM samples must be finite and non-negative (rss -1 means unavailable)")
    count = len(samples)
    peak_index = max(range(count), key=lambda index: samples[index].used_bytes)
    if count > max_points:
        stride = -(-count // (max_points - 3))
        keep = sorted(set(range(0, count, stride)) | {0, peak_index, count - 1})
    else:
        keep = list(range(count))
    first, peak, last = samples[0], samples[peak_index], samples[-1]
    return {
        "ceiling_gib": round(ceiling_bytes / GIB, 3),
        "ram_total_bytes": int(total_bytes),
        "baseline": {"rss_bytes": first.rss_bytes, "used_bytes": first.used_bytes},
        "peak": {"rss_bytes": peak.rss_bytes, "used_bytes": peak.used_bytes, "at_seconds": round(peak.t_s, 3)},
        "max_rss_bytes": max(sample.rss_bytes for sample in samples),
        "retained_rss_bytes": last.rss_bytes,
        "headroom_gib": round((ceiling_bytes - peak.used_bytes) / GIB, 3),
        "source": source,
        "interval_seconds": interval_s,
        "sample_count": count,
        "samples": [[round(samples[i].t_s, 3), samples[i].rss_bytes, samples[i].used_bytes] for i in keep],
        "status": "pass" if peak.used_bytes < ceiling_bytes else "fail",
    }


def resolve_loader_modules(import_module: Callable = importlib.import_module) -> tuple:
    """Import torch and pandas lazily. A missing one means the load was not measured, never a pass."""
    loaded = {}
    for name in ("torch", "pandas"):
        try:
            loaded[name] = import_module(name)
        except ImportError:
            raise CheckSkipped(CHECK_NOT_RUN, f"{name} is not installed; RAM load not measured") from None
    return loaded["pandas"], loaded["torch"]


def _token_facts(seqs: Any, clss: Any) -> dict:
    token_min, token_max = int(seqs.min()), int(seqs.max())
    if token_min < 0 or token_max > 3:
        raise AssetError("alphabet", RAM_STAGE_LOAD, f"token values {token_min} to {token_max} lie outside 0 to 3")
    return {
        "seqs_shape": tuple(int(size) for size in seqs.shape),
        "token_min": token_min,
        "token_max": token_max,
        "classes_shape": tuple(int(size) for size in clss.shape),
    }


def load_gosai_dataset_probe(
    csv_path: Path, *, upstream_class: Optional[Callable] = None, loader_modules: Optional[tuple] = None
) -> dict:
    """Run the load being measured, free it, and return its facts.

    With upstream_class (a no-argument callable that builds the cloned GosaiDataset) the real class runs.
    Otherwise the three pinned upstream statements run against csv_path, which is a proxy for that class.
    """
    started = time.monotonic()
    dataset = frame = seqs = clss = None
    try:
        if upstream_class is not None:
            variant = RAM_VARIANT_UPSTREAM
            dataset = upstream_class()
            seqs, clss = dataset.seqs, dataset.clss
        else:
            variant = RAM_VARIANT_PINNED
            pandas, torch = resolve_loader_modules() if loader_modules is None else loader_modules
            frame = pandas.read_csv(csv_path)
            for column in RAM_LOAD_COLUMNS:
                if column not in frame.columns:
                    raise AssetError("schema", RAM_STAGE_LOAD, f"column {column!r} is missing")
            try:
                seqs = torch.tensor(frame["seq"].apply(lambda x: [DNA_ALPHABET[c] for c in x]).tolist())
            except KeyError:
                raise AssetError("alphabet", RAM_STAGE_LOAD, "a sequence holds a character outside A, C, G, T") from None
            clss = torch.tensor(frame[["hepg2", "k562", "sknsh"]].to_numpy())
        facts = _token_facts(seqs, clss)
    finally:
        dataset = frame = seqs = clss = None
        gc.collect()
    return {"variant": variant, **facts, "seconds": round(time.monotonic() - started, 3)}


def _train_file(data_root: Path) -> tuple:
    manifest = parse_manifest(DATA_MANIFEST)
    spec = next(item for item in manifest.assets if PurePosixPath(item.rel_path).name == RAM_TRAIN_FILE_NAME)
    return spec.rel_path, _asset_file(data_root, spec.rel_path)


def _package_versions() -> dict:
    versions = {}
    for name in ("pandas", "torch", "psutil", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _store_ram_outputs(report_path: Path, data_assets_result: Mapping, log: dict, *, strict: bool) -> Path:
    log_path = report_path.parent / RAM_LOG_FILE_NAME
    report = {key: value for key, value in data_assets_result.items() if key != "report_path"}
    report["ram"] = {
        "status": log["status"],
        "variant": log.get("variant"),
        "peak_used_bytes": log.get("peak", {}).get("used_bytes"),
        "retained_rss_bytes": log.get("retained_rss_bytes"),
        "headroom_gib": log.get("headroom_gib"),
    }
    try:
        _atomic_write_json(log_path, sanitize_value(log))
        _atomic_write_json(report_path, sanitize_value(report))
    except SnapshotError as storage_error:
        if strict:
            raise
        print(f"WARNING: could not store the RAM check files: {storage_error}")
    return log_path


def run_ram_check(
    config: ResolvedConfig,
    data_assets_result: Mapping,
    *,
    probe: Optional[RuntimeProbe] = None,
    load: Optional[Callable] = None,
    interval_s: float = RAM_SAMPLE_INTERVAL_S,
    read_state: Optional[Callable] = None,
) -> dict:
    """Track RAM while the Gosai training file loads, write ram_log.json, and add a summary to data_assets.json.

    Low free RAM before the load, or system RAM at the ceiling during it, raises ram_budget naming
    the stage dataset_load. A failed run keeps a failed log and re-raises. No tracking-store call happens here.
    """
    if data_assets_result.get("status") != "pass":
        raise ValueError("run_ram_check needs a data_assets result that passed")
    report_path = Path(data_assets_result["report_path"])
    ceiling_bytes = config.settings.data_assets.ram_ceiling_gib * GIB
    minimum_bytes = config.settings.env_check.min_free_ram_gib * GIB
    reader = (lambda: read_ram_state(probe)) if read_state is None else read_state
    rel_path, csv_path = _train_file(config.path("data_root"))
    if not csv_path.is_file():
        raise AssetError("missing", rel_path, "the training file is absent before the RAM load")
    if load is None:
        load = functools.partial(load_gosai_dataset_probe, loader_modules=resolve_loader_modules())
    log = {
        "schema_version": RAM_LOG_SCHEMA_VERSION,
        "stage": ASSET_STAGE,
        "ram_stage": RAM_STAGE_LOAD,
        "load": RAM_LOAD_NAME,
        "run_key": data_assets_result["run_key"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "variant": None,
        "ceiling_gib": round(ceiling_bytes / GIB, 3),
        "min_free_ram_gib": config.settings.env_check.min_free_ram_gib,
        "runtime": {"python_version": platform.python_version(), "packages": _package_versions()},
        "load_details": None,
        "seconds": None,
        "kernel_peak_rss_bytes": None,
        "sampler_error": None,
        "status": "fail",
        "failure": None,
    }
    tracker = None
    try:
        _total, available, _rss, _source = reader()
        if available < minimum_bytes:
            raise AssetError(
                "ram_budget",
                RAM_STAGE_LOAD,
                f"available RAM {available / GIB:.2f} GiB is below the required {minimum_bytes / GIB:.2f} GiB before the load",
                stage=RAM_STAGE_LOAD,
            )
        load_started = time.monotonic()
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=ceiling_bytes, read_state=reader, interval_s=interval_s) as tracker:
            details = dict(load(csv_path) or {})
        seconds = round(time.monotonic() - load_started, 3)
    except CheckSkipped:
        raise
    except Exception as exc:
        known = isinstance(exc, (AssetError, EnvCheckError))
        log["failure"] = {
            "reason": exc.reason if known else "load_error",
            "stage": RAM_STAGE_LOAD,
            "message": str(exc) if known else f"{type(exc).__name__} during {RAM_STAGE_LOAD}",
        }
        if tracker is not None and tracker.samples:
            log.update(
                summarize_ram(
                    tracker.samples,
                    ceiling_bytes=ceiling_bytes,
                    total_bytes=tracker.total_bytes,
                    source=tracker.source,
                    interval_s=interval_s,
                )
            )
            log["status"] = "fail"
        _store_ram_outputs(report_path, data_assets_result, log, strict=False)
        raise
    log.update(
        summarize_ram(
            tracker.samples,
            ceiling_bytes=ceiling_bytes,
            total_bytes=tracker.total_bytes,
            source=tracker.source,
            interval_s=interval_s,
        )
    )
    log.update(
        variant=details.get("variant"),
        load_details=details,
        seconds=seconds,
        kernel_peak_rss_bytes=read_peak_rss(probe),
        sampler_error=None if tracker.sampler_error is None else type(tracker.sampler_error).__name__,
    )
    log_path = _store_ram_outputs(report_path, data_assets_result, log, strict=True)
    return {**log, "log_path": log_path, "report_path": report_path}


def format_ram_check(result: Mapping) -> str:
    """Render one block: status, variant, ceiling, baseline, peak, retained RSS, headroom, seconds, samples."""
    variant = result.get("variant")
    proxy = ": proxy for upstream class" if variant == RAM_VARIANT_PINNED else ""
    lines = [f"ram_check [{result['status']}] stage: {result['ram_stage']} | load: {result['load']} ({variant}{proxy})"]
    if "peak" in result:
        baseline, peak = result["baseline"], result["peak"]
        lines += [
            f"  ceiling {result['ceiling_gib']:.2f} GiB | system total {_ram_gib(result['ram_total_bytes'])} ({result['source']})",
            f"  baseline system {_ram_gib(baseline['used_bytes'])} | process {_ram_gib(baseline['rss_bytes'])}",
            f"  peak     system {_ram_gib(peak['used_bytes'])} | process {_ram_gib(peak['rss_bytes'])} at {peak['at_seconds']} s",
            f"  retained process {_ram_gib(result['retained_rss_bytes'])} | headroom {result['headroom_gib']:.2f} GiB",
        ]
        if result.get("seconds") is not None:
            lines.append(f"  load {result['seconds']} s | samples {result['sample_count']} every {result['interval_seconds']} s")
        if result.get("kernel_peak_rss_bytes") is not None:
            lines.append(f"  process lifetime peak {_ram_gib(result['kernel_peak_rss_bytes'])} (kernel counter, cross-check)")
    if result.get("failure") is not None:
        lines.append(f"  FAIL [{result['failure']['reason']}] {result['failure']['message']}")
    return "\n".join(lines)

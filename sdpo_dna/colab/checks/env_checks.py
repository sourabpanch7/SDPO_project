"""BL-002 offline (logic-only) checks against a fake torch (notebook cell 10).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import tempfile
from collections import namedtuple
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from ..config import load_snapshot, OverrideDomainError, OverrideTypeError, resolve_config, ResolvedConfig
from ..env_check import ENV_CHECK_FILE_NAME, EnvCheckError, GIB, run_env_check, RuntimeProbe
from ..verification import expect_error, run_check


DiskUsage = namedtuple("DiskUsage", "total used free")


def make_fake_torch(
    *,
    available: bool = True,
    name: str = "Tesla T4",
    capability: tuple[int, int] = (7, 5),
    free_gib: float = 14.0,
    total_gib: float = 15.0,
    cuda_version: str | None = "12.4",
    emulation_keyword: bool = True,
    native_flag: bool = False,
    probe_dtype: str | None = None,
) -> SimpleNamespace:
    """A stand-in torch. The default bf16 call reports True through emulation, like a real T4."""

    class FakeTensor:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype

        def __matmul__(self, other: "FakeTensor") -> "FakeTensor":
            return FakeTensor(probe_dtype or self.dtype)

    if emulation_keyword:

        def is_bf16_supported(including_emulation: bool = True) -> bool:
            return True if including_emulation else native_flag

    else:

        def is_bf16_supported() -> bool:
            return True

    cuda = SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: 1 if available else 0,
        get_device_name=lambda index: name,
        get_device_capability=lambda index: capability,
        mem_get_info=lambda index: (int(free_gib * GIB), int(total_gib * GIB)),
        is_bf16_supported=is_bf16_supported,
        synchronize=lambda device=None: None,
        empty_cache=lambda: None,
    )
    return SimpleNamespace(
        __version__="2.0.0+fake",
        version=SimpleNamespace(cuda=cuda_version),
        cuda=cuda,
        backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 90100)),
        device=lambda kind, index=0: (kind, index),
        float32="torch.float32",
        float16="torch.float16",
        bfloat16="torch.bfloat16",
        ones=lambda shape, device=None, dtype=None: FakeTensor(dtype),
    )


def _missing(module: str) -> Callable[[], Any]:
    def load() -> Any:
        raise ImportError(f"No module named '{module}'")

    return load


def make_probe(
    torch: Any = None,
    *,
    psutil_ram: tuple[float, float] | None = (25.0, 20.0),
    meminfo: str | None = None,
    disk_free_gib: float = 50.0,
) -> RuntimeProbe:
    """Build a probe from fakes. torch=None simulates a missing torch."""

    def load_psutil() -> Any:
        if psutil_ram is None:
            raise ImportError("No module named 'psutil'")
        total, available = psutil_ram
        memory = SimpleNamespace(total=int(total * GIB), available=int(available * GIB))
        return SimpleNamespace(virtual_memory=lambda: memory)

    def read_meminfo() -> str:
        if meminfo is None:
            raise FileNotFoundError("meminfo is unavailable")
        return meminfo

    return RuntimeProbe(
        load_torch=_missing("torch") if torch is None else (lambda: torch),
        load_psutil=load_psutil,
        disk_usage=lambda path: DiskUsage(int(100 * GIB), int((100 - disk_free_gib) * GIB), int(disk_free_gib * GIB)),
        read_meminfo=read_meminfo,
    )


def env_config(workspace: str, **needs: Any) -> ResolvedConfig:
    return resolve_config(base_path=workspace, overrides={"env_check": needs} if needs else None, environ={})


def expect_reason(reason: str, config: ResolvedConfig, probe: RuntimeProbe) -> EnvCheckError:
    try:
        run_env_check(config, probe, write=False, echo=False)
    except EnvCheckError as exc:
        assert exc.reason == reason, f"expected {reason}, got {exc.reason}: {exc.detail}"
        assert exc.result is not None and exc.result["status"] == "fail"
        return exc
    raise AssertionError(f"no EnvCheckError({reason}) raised")


def passing(config: ResolvedConfig, probe: RuntimeProbe) -> dict[str, Any]:
    return run_env_check(config, probe, write=False, echo=False)


def check_no_gpu_fails() -> None:
    """The single no-GPU test. BL-034 reuses it as the module check."""
    with tempfile.TemporaryDirectory() as workspace:
        config = env_config(workspace)
        exc = expect_reason("no_gpu", config, make_probe(make_fake_torch(available=False)))
        assert exc.result["gpu_name"] is None and exc.result["vram_total_bytes"] is None, "no CPU fallback fields"
        assert exc.result["precision"]["actual"] is None
        cpu_build = expect_reason("no_gpu", config, make_probe(make_fake_torch(available=False, cuda_version=None)))
        assert "CPU-only" in cpu_build.detail


def check_bf16_gate_on_t4() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        assert make_fake_torch().cuda.is_bf16_supported() is True, "the naive gate would pass on a T4"
        exc = expect_reason("bf16_emulated", env_config(workspace, requested_precision="bf16"), make_probe(make_fake_torch()))
        assert exc.result["precision"]["actual"] is None
        for requested in ("fp16", "fp32"):
            result = passing(env_config(workspace, requested_precision=requested), make_probe(make_fake_torch()))
            precision = result["precision"]
            assert precision["requested"] == requested == precision["actual"], precision
            assert precision["native_bf16"] is False
            assert precision["signals_used"] == ["compute_capability_native", "no_emulation_flag"]
        unset = passing(env_config(workspace), make_probe(make_fake_torch()))
        assert unset["precision"]["requested"] is None and unset["precision"]["actual"] is None
        assert unset["precision"]["recommendation"].startswith("fp32 or fp16")


def check_precision_signal_edges() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        expect_reason("precision_signal_conflict", env_config(workspace), make_probe(make_fake_torch(native_flag=True)))
        old_torch = make_fake_torch(emulation_keyword=False)
        exc = expect_reason("bf16_emulated", env_config(workspace, requested_precision="bf16"), make_probe(old_torch))
        assert exc.result["precision"]["signals_used"] == ["compute_capability_native"]
        mismatched = make_fake_torch(probe_dtype="torch.float32")
        expect_reason("precision_mismatch", env_config(workspace, requested_precision="fp16"), make_probe(mismatched))


def check_gpu_model_policy() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        torch = make_fake_torch(name="NVIDIA A100", capability=(8, 0), native_flag=True)
        result = passing(env_config(workspace, requested_precision="bf16"), make_probe(torch))
        assert result["precision"]["actual"] == "bf16" and result["precision"]["native_bf16"] is True
        assert [item["reason"] for item in result["warnings"]] == ["unexpected_gpu"]
        expect_reason("unexpected_gpu", env_config(workspace, strict_gpu_model=True), make_probe(torch))


def check_install_failures() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = env_config(workspace)
        expect_reason("torch_missing", config, make_probe(None))
        expect_reason("cpu_only_torch", config, make_probe(make_fake_torch(cuda_version=None)))


def check_ram_sources() -> None:
    meminfo = "MemTotal:       16384000 kB\nMemFree:         100000 kB\nMemAvailable:    9000000 kB"
    with tempfile.TemporaryDirectory() as workspace:
        config = env_config(workspace)
        result = passing(config, make_probe(make_fake_torch(), psutil_ram=None, meminfo=meminfo))
        assert result["ram_source"] == "/proc/meminfo" and result["ram_total_bytes"] == 16384000 * 1024
        expect_reason("ram_unavailable", config, make_probe(make_fake_torch(), psutil_ram=None, meminfo=None))


def check_resource_minimums() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = env_config(workspace)
        expect_reason("low_free_disk", config, make_probe(make_fake_torch(), disk_free_gib=0.0))
        expect_reason("low_free_vram", config, make_probe(make_fake_torch(free_gib=1.0)))
        expect_reason("low_free_ram", config, make_probe(make_fake_torch(), psutil_ram=(25.0, 1.0)))
        relaxed = env_config(workspace, min_free_disk_gib=0.0)
        assert passing(relaxed, make_probe(make_fake_torch(), disk_free_gib=0.0))["status"] == "pass"


def check_storage_and_redaction() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = env_config(workspace, requested_precision="fp16")
        secret_name = "https://user:s3cr3t-value@host.example/T4?token=s3cr3t-value"
        result = run_env_check(config, make_probe(make_fake_torch(name=secret_name)), echo=False)
        stored_path = config.snapshot_path(result["run_key"]).parent / ENV_CHECK_FILE_NAME
        assert load_snapshot(stored_path) == result, "env_check.json must reload equal to the result"
        assert "s3cr3t" not in stored_path.read_text(encoding="utf-8"), "secret-looking value leaked"
        snapshot = load_snapshot(config.snapshot_path(result["run_key"]))
        assert snapshot["status"] == "completed"
        assert snapshot["precision"]["requested"] == "fp16" == snapshot["precision"]["actual"]

        failed_config = env_config(workspace)
        try:
            run_env_check(failed_config, make_probe(make_fake_torch(available=False)), echo=False)
        except EnvCheckError as exc:
            failed_key = exc.result["run_key"]
        else:
            raise AssertionError("a no-GPU run did not raise")
        failed_path = failed_config.snapshot_path(failed_key).parent / ENV_CHECK_FILE_NAME
        stored = load_snapshot(failed_path)
        assert stored["status"] == "fail" and stored["failures"][0]["reason"] == "no_gpu"
        assert load_snapshot(failed_config.snapshot_path(failed_key))["status"] == "failed"


def check_env_check_settings() -> None:
    expect_error(OverrideDomainError, "env_check.requested_precision", environ={}, overrides={"env_check": {"requested_precision": "fp8"}})
    expect_error(OverrideTypeError, "env_check.strict_gpu_model", environ={}, overrides={"env_check": {"strict_gpu_model": "yes"}})
    expect_error(OverrideDomainError, "env_check.min_free_vram_gib", environ={}, overrides={"env_check": {"min_free_vram_gib": -1}})


def run_env_checks() -> None:
    """Run the BL-002 logic-only checks."""
    run_check("B2-AC4", "no-GPU failure path (logic only)", "EnvCheckError(no_gpu); no CPU fallback",
              "fake torch", "BL-034 module check", check_no_gpu_fails)
    run_check("B2-AC3", "bf16 gate on a T4 (logic only)", "bf16 fails; fp16, fp32 pass; actual equals probe",
              "precision record", "BL-010, BL-011", check_bf16_gate_on_t4)
    run_check("B2-AC3", "precision signal edges (logic only)", "conflict, old PyTorch, probe mismatch",
              "precision record", "BL-010", check_precision_signal_edges)
    run_check("B2-AC1", "GPU model policy (logic only)", "non-T4 warns; strict flag fails",
              "warnings", "owner decision E1", check_gpu_model_policy)
    run_check("B2-AC1", "torch install failures (logic only)", "torch_missing and cpu_only_torch",
              "error reason", "BL-003", check_install_failures)
    run_check("B2-AC1", "RAM sources (logic only)", "psutil, /proc/meminfo, then explicit error",
              "ram fields", "BL-003", check_ram_sources)
    run_check("B2-AC1", "resource minimums (logic only)", "low VRAM, RAM, disk fail; minimums come from config",
              "error reason", "BL-007", check_resource_minimums)
    run_check("B2-AC1", "storage and redaction (logic only)", "env_check.json reloads equal; failed run kept; secrets redacted",
              "env_check.json", "BL-011, BL-012", check_storage_and_redaction)
    run_check("B2-AC1", "env_check settings validation", "invalid precision, flag, and minimum rejected",
              "errors", "BL-001", check_env_check_settings)

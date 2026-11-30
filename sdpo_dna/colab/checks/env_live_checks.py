"""BL-002 checks that need the live T4 runtime (notebook cell 48).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import functools
import shutil
import subprocess
from collections.abc import Mapping
from typing import Any

from ..config import resolve_config, ResolvedConfig
from ..env_check import _read_ram, EnvCheckError, GIB, run_env_check, RuntimeProbe
from ..verification import CHECK_NOT_RUN, CheckSkipped, run_check
from .env_checks import _missing


def _nvidia_smi() -> tuple[str, int]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"nvidia-smi is unavailable: {exc}") from exc
    name, memory_mib = (part.strip() for part in completed.stdout.splitlines()[0].rsplit(",", 1))
    return name, int(float(memory_mib))


def _require_t4(env_check_result: Mapping[str, Any]) -> dict[str, Any]:
    if env_check_result["status"] != "pass" or "T4" not in str(env_check_result["gpu_name"]):
        raise CheckSkipped(CHECK_NOT_RUN, f"not a T4 runtime (gpu: {env_check_result['gpu_name']})")
    return dict(env_check_result)


def check_t4_values(env_check_result: Mapping[str, Any]) -> None:
    result = _require_t4(env_check_result)
    smi_name, smi_mib = _nvidia_smi()
    assert smi_name == result["gpu_name"], (smi_name, result["gpu_name"])
    assert abs(result["vram_total_bytes"] / 1024**2 - smi_mib) <= 0.05 * smi_mib, "VRAM differs from nvidia-smi"
    disk = shutil.disk_usage(result["disk_path"])
    assert disk.total == result["disk_total_bytes"] and abs(disk.free - result["disk_free_bytes"]) <= GIB
    meminfo_total, _, _ = _read_ram(RuntimeProbe(load_psutil=_missing("psutil")))
    assert abs(meminfo_total - result["ram_total_bytes"]) <= 0.01 * meminfo_total, "RAM differs from /proc/meminfo"


def check_t4_precision_table(live_config: ResolvedConfig, env_check_result: Mapping[str, Any]) -> None:
    result = _require_t4(env_check_result)
    signals = result["precision"]["signals"]
    if signals["no_emulation_flag"] is None:
        raise CheckSkipped(CHECK_NOT_RUN, "installed PyTorch has no including_emulation signal")
    assert len(set(signals.values())) == 1, f"capability and including_emulation=False disagree: {signals}"
    rows = []
    for requested in ("bf16", "fp16", "fp32"):
        config = resolve_config(
            base_path=live_config.base_path, overrides={"env_check": {"requested_precision": requested}}, environ={}
        )
        try:
            outcome = run_env_check(config, write=False, echo=False)
            rows.append((requested, "pass", outcome["precision"]["actual_dtype"]))
        except EnvCheckError as exc:
            rows.append((requested, exc.reason, exc.result["precision"]["actual_dtype"]))
    print("T4 precision table (request, verdict, probe dtype):", rows)
    expected = [("bf16", "bf16_emulated", None), ("fp16", "pass", "torch.float16"), ("fp32", "pass", "torch.float32")]
    assert rows == expected, rows


def check_cpu_runtime_halts() -> None:
    raise CheckSkipped(CHECK_NOT_RUN, "a GPU runtime passed; run the notebook on a CPU runtime to see the no_gpu halt")


def run_live_env_checks(config: ResolvedConfig, env_check_result: Mapping[str, Any]) -> None:
    """Compare env_check with nvidia-smi, /proc/meminfo and the disk on a live T4."""
    run_check("B2-AC1", "T4 values vs nvidia-smi, meminfo, disk", "each value within tolerance",
              "env_check.json", "BL-003, BL-011", functools.partial(check_t4_values, env_check_result))
    run_check("B2-AC3", "T4 bf16, fp16, fp32 table", "bf16_emulated; fp16 and fp32 pass with matching dtype",
              "three-row table", "BL-010", functools.partial(check_t4_precision_table, config, env_check_result))
    run_check("B2-AC2", "CPU runtime halts at env_check", "no_gpu raised; no later cell runs",
              "error", "BL-034", check_cpu_runtime_halts)

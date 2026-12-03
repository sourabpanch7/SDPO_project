"""Live gate: GPU, VRAM and disk (definitions of notebook cell 24).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import GIB, ResolvedConfig


# Live gate: GPU, VRAM, disk. A failure raises, so Run all stops here (as the DNA notebook's env_check gate does).
class EnvCheckError(RuntimeError):
    def __init__(self, reason: str, message: str, result: Mapping[str, Any]) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason, self.result = reason, dict(result)


def run_env_check(config: ResolvedConfig) -> dict[str, Any]:
    import torch

    settings = config.settings.env_check
    local_disk = shutil.disk_usage("/content" if Path("/content").is_dir() else tempfile.gettempdir())
    result: dict[str, Any] = {
        "status": "pass", "torch_version": torch.__version__, "cuda_runtime_version": torch.version.cuda,
        "gpu_name": None, "vram_total_gib": None, "vram_free_gib": None, "capability": None,
        "local_disk_free_gib": round(local_disk.free / GIB, 2),
        "base_path_disk_free_gib": round(shutil.disk_usage(config.base_path).free / GIB, 2), "notes": [],
    }
    if not torch.cuda.is_available():
        result["status"] = "cpu"
        if settings.require_gpu:
            raise EnvCheckError("no_gpu", "no CUDA device; choose a T4 runtime (Runtime > Change runtime type)", result)
        result["notes"].append("running on CPU: only the rescore stage is practical")
        return result
    free, total = torch.cuda.mem_get_info()
    properties = torch.cuda.get_device_properties(0)
    result.update(gpu_name=properties.name, vram_total_gib=round(total / GIB, 2), vram_free_gib=round(free / GIB, 2),
                  capability=f"{properties.major}.{properties.minor}")
    if settings.expected_gpu_name not in properties.name:
        result["notes"].append(f"GPU is {properties.name}, not {settings.expected_gpu_name}; timings will differ")
    if free / GIB < settings.min_free_vram_gib:
        raise EnvCheckError("vram", f"{free / GIB:.1f} GiB free, need {settings.min_free_vram_gib}", result)
    if local_disk.free / GIB < settings.min_free_disk_gib:
        raise EnvCheckError("disk", f"{local_disk.free / GIB:.1f} GiB free locally, need {settings.min_free_disk_gib}", result)
    return result

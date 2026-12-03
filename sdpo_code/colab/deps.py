"""Pinned third-party requirements and the version test of the dependency cell (definitions of notebook cell 22).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import importlib.metadata


from .tracking import MLFLOW_REQUIREMENT


REQUIRED_PACKAGES: dict[str, str] = {
    "transformers": "transformers==4.51.3",
    "peft": "peft==0.15.2",
    "mlflow": MLFLOW_REQUIREMENT,
    "human_eval": "human-eval==1.0.3",
    "datasets": "datasets>=2.19",
    "huggingface_hub": "huggingface-hub>=0.30,<1.0",
    "safetensors": "safetensors>=0.4.3",
    "accelerate": "accelerate>=0.26",
}


def requirement_met(module_name: str, requirement: str) -> bool:
    """True when the module imports and its installed version satisfies the specifier."""
    if importlib.util.find_spec(module_name) is None:
        return False
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return True
    parsed = Requirement(requirement)
    try:
        installed = importlib.metadata.version(parsed.name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return parsed.specifier.contains(installed, prereleases=True)

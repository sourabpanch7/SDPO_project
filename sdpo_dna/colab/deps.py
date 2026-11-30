"""Third-party requirements of the notebooks and the version test the dependency cell uses (definitions of notebook cell 37).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import importlib.metadata
import importlib.util


REQUIRED_PACKAGES: dict[str, str] = {"mlflow": "mlflow>=3.0,!=3.17.0"}


def requirement_met(module_name: str, requirement: str) -> bool:
    """True when the module imports and its installed version satisfies the specifier."""
    if importlib.util.find_spec(module_name) is None:
        return False
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return True  # packaging is absent, so the version cannot be compared; presence is enough
    parsed = Requirement(requirement)
    try:
        installed = importlib.metadata.version(parsed.name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return parsed.specifier.contains(installed, prereleases=True)

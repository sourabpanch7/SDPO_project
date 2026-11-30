"""
Saving and loading model weights and training progress.

In JAX, model weights are just a nested dictionary of arrays (a "pytree").
We convert every array to NumPy and save the whole thing with Python's pickle.
That is simple, works on TPU, CPU and GPU, and the files can be opened anywhere.

Writing is "atomic": we first write to a temporary file and then rename it, so a
Colab disconnect in the middle of saving never leaves a half-written file.
"""

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np


def to_numpy(tree: Any) -> Any:
    """Copy every array in a nested structure from the accelerator to normal memory."""
    return jax.tree_util.tree_map(lambda x: np.asarray(x) if hasattr(x, "shape") else x, jax.device_get(tree))


def save(path: Path, data: Any) -> None:
    """Save any nested structure of arrays (and plain Python values) to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            pickle.dump(to_numpy(data), file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def load(path: Path) -> Any:
    """Load something written by `save`. Only open files you created yourself:
    pickle files can run code when loaded."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    with open(path, "rb") as file:
        return pickle.load(file)


def load_params(path: Path) -> dict:
    """Load only the model weights from a file written by this project."""
    data = load(path)
    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"{path} does not look like a weights file from this project")
    return data["params"]

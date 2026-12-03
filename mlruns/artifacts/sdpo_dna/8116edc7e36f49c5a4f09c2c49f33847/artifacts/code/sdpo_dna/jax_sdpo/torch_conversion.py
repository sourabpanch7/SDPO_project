"""
Convert the authors' PyTorch checkpoints into JAX weight files.

You run this ONCE (scripts/01_convert_checkpoints.py). After that, training and
evaluation only need JAX. This file is the only place (besides the optional
PyTorch oracle) that imports PyTorch.

How the conversion works
------------------------
A PyTorch checkpoint stores weights in a flat dictionary with dotted names:
    "backbone.convs.7.weight" -> tensor of shape (128, 128, 9)
We remove the prefix ("backbone.") and split the rest at the dots to build a
nested dictionary:
    params["convs"]["7"]["weight"] -> NumPy array of shape (128, 128, 9)
Our JAX functions read the weights with exactly these names, so no reshaping is
needed.
"""

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from . import checkpoints


class _TolerantUnpickler(pickle.Unpickler):
    """Checkpoints also store training metadata that refers to classes from
    libraries we may not have installed (for example hydra or wandb). We do not need
    that metadata, so unknown classes are replaced by an empty placeholder."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return type(name, (_Placeholder,), {"__module__": module})


class _Placeholder(dict):
    """Accepts whatever the pickle file tries to store in it. It is a dict so that
    dictionary-like metadata (such as Lightning's AttributeDict) still loads."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.state = state


class _TolerantPickleModule:
    Unpickler = _TolerantUnpickler
    load = staticmethod(lambda file, **kwargs: _TolerantUnpickler(file, **kwargs).load())


def read_torch_checkpoint(path: Path) -> dict:
    """Open a PyTorch Lightning .ckpt file on the CPU and return its contents."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    # weights_only=False is needed because Lightning checkpoints contain more than
    # tensors. Only do this with files from a source you trust.
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_TolerantPickleModule)


def state_dict_to_nested(state_dict: dict, prefix: str) -> dict:
    """{"prefix.a.b.weight": tensor} -> {"a": {"b": {"weight": numpy array}}}."""
    nested: dict = {}
    for full_name, tensor in state_dict.items():
        if not full_name.startswith(prefix):
            continue
        name = full_name[len(prefix):]
        if name.endswith("num_batches_tracked"):
            continue  # a BatchNorm counter, not a weight
        parts = name.split(".")
        node = nested
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = tensor.detach().cpu().numpy().astype(np.float32)
    if not nested:
        raise ValueError(f"no weights starting with '{prefix}' were found in the checkpoint")
    return nested


def _plain(value: Any) -> Any:
    """Turn dict-like hyper-parameter objects into ordinary dictionaries."""
    if hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Diffusion model
# ---------------------------------------------------------------------------
def convert_diffusion_checkpoint(ckpt_path: Path, output_path: Path) -> dict:
    """Convert `pretrained.ckpt` (the MDLM model trained by the DRAKES authors).

    We use the normal weights (`state_dict`), not the EMA copy, because that is what
    the authors' SDPO scripts load and sample from.
    """
    checkpoint = read_torch_checkpoint(ckpt_path)
    params = state_dict_to_nested(checkpoint["state_dict"], prefix="backbone.")
    if any(name.startswith("cls_") for name in params):
        raise ValueError("this checkpoint uses classifier-free guidance layers, which this project does not support")
    num_convs = len(params["convs"])
    hidden_dim = params["linear"]["weight"].shape[0]
    meta = {"kind": "diffusion", "source": str(ckpt_path), "num_conv_layers": num_convs, "hidden_dim": hidden_dim}
    checkpoints.save(output_path, {"params": params, "meta": meta})
    print(f"Converted diffusion model: {num_convs} conv layers, hidden size {hidden_dim} -> {output_path}")
    return meta


# ---------------------------------------------------------------------------
# gReLU / Enformer oracles
# ---------------------------------------------------------------------------
SUPPORTED_ORACLE_TYPES = ("EnformerPretrainedModel", "EnformerModel")


def describe_oracle_checkpoint(ckpt_path: Path) -> dict:
    """Read what kind of model a gReLU checkpoint contains, without converting it."""
    checkpoint = read_torch_checkpoint(ckpt_path)
    hyper = _plain(checkpoint.get("hyper_parameters", {}))
    return {
        "model_params": hyper.get("model_params", {}),
        "train_params": hyper.get("train_params", {}),
        "num_weights": len(checkpoint.get("state_dict", {})),
    }


def oracle_activation_name(train_params: dict) -> str:
    """Which function gReLU applies to the raw output (LightningModel.initialize_activation)."""
    task = str(train_params.get("task", "regression")).lower()
    loss = str(train_params.get("loss", "mse")).lower()
    if task == "regression":
        return "exp" if loss == "poisson" else "identity"
    if task == "binary":
        return "sigmoid"
    if task == "multiclass":
        return "softmax"
    raise ValueError(f"unknown gReLU task {task!r}")


def convert_oracle_checkpoint(ckpt_path: Path, output_path: Path) -> dict:
    """Convert a gReLU Enformer oracle checkpoint into a JAX weight file."""
    checkpoint = read_torch_checkpoint(ckpt_path)
    hyper = _plain(checkpoint.get("hyper_parameters", {}))
    model_params = hyper.get("model_params", {})
    train_params = hyper.get("train_params", {})
    model_type = model_params.get("model_type")
    if model_type not in SUPPORTED_ORACLE_TYPES:
        raise ValueError(
            f"{Path(ckpt_path).name} contains a '{model_type}' model. The JAX port supports "
            f"{SUPPORTED_ORACLE_TYPES}. Use the PyTorch oracle for this one (--oracle-backend torch)."
        )
    params = state_dict_to_nested(checkpoint["state_dict"], prefix="model.")
    meta = {
        "kind": "oracle",
        "source": str(ckpt_path),
        "model_type": model_type,
        "crop_len": int(model_params.get("crop_len", 0) or 0),
        "final_pool_func": model_params.get("final_pool_func", "avg"),
        "activation": oracle_activation_name(train_params),
        "n_tasks": int(params["head"]["channel_transform"]["conv"]["layer"]["weight"].shape[0]),
        "num_transformer_blocks": len(params["embedding"]["transformer_tower"]["blocks"]),
    }
    if meta["final_pool_func"] not in ("avg", "max", None):
        raise ValueError(f"unsupported final pooling {meta['final_pool_func']!r}")
    checkpoints.save(output_path, {"params": params, "meta": meta})
    print(f"Converted oracle ({model_type}, {meta['n_tasks']} outputs, activation {meta['activation']}) -> {output_path}")
    return meta

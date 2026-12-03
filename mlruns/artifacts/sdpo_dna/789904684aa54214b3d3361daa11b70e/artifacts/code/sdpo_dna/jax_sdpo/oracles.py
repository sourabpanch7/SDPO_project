"""
One simple interface for the reward models, with two interchangeable backends.

    oracle = load_oracle("oracle_eval", config)
    scores = oracle.predict(["ACGT...", ...])     # NumPy array (n_sequences, n_outputs)

Backends
--------
* "jax"   (default): our JAX port of gReLU's Enformer (enformer_oracle.py). Runs on TPU.
* "torch" (fallback): the authors' original PyTorch model via the gReLU library,
          run on the CPU (or a GPU if one exists). Slower, but it is the reference.
          Use it to double-check the JAX port (scripts/02_check_oracle_parity.py)
          or if a checkpoint holds a model type the JAX port does not support.

Output columns
--------------
* activity oracles (finetune / eval): 3 columns = HepG2, K562, SK-N-SH activity.
  SDPO uses column 0 (HepG2).
* ATAC oracle: 7 columns = accessibility probability in 7 cell lines; the paper's
  ATAC-Acc uses column 1 (> 0.5 counts as accessible), like upstream.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoints, devices
from .config import DATA_FILE_NAMES, JAX_WEIGHT_FILES, ExperimentConfig
from .data import find_file, tokenize
from .enformer_oracle import enformer_forward


class JaxOracle:
    def __init__(self, weights_path: Path, batch_size: int = 512):
        data = checkpoints.load(weights_path)
        self.meta = data["meta"]
        self.name = Path(weights_path).stem
        self.batch_size = devices.round_up_to_devices(batch_size)
        # The oracle is large (~250 million numbers), so copy it to the TPU once.
        self.params = devices.replicate(jax.tree_util.tree_map(jnp.asarray, data["params"]))

    def predict(self, sequences: list) -> np.ndarray:
        tokens = tokenize(sequences)
        # Small requests use a smaller batch; otherwise pad the last chunk to the full
        # batch size so JAX compiles only once.
        batch_size = min(self.batch_size, devices.round_up_to_devices(len(tokens)))
        outputs = []
        for start in range(0, len(tokens), batch_size):
            chunk = tokens[start:start + batch_size]
            padded = np.zeros((batch_size, chunk.shape[1]), dtype=np.int32)
            padded[: len(chunk)] = chunk
            one_hot = np.eye(4, dtype=np.float32)[padded].transpose(0, 2, 1)   # (B, 4, L)
            predictions = enformer_forward(
                self.params, devices.shard_batch(one_hot),
                activation=self.meta["activation"],
                crop_len=self.meta["crop_len"],
                final_pool_func=self.meta["final_pool_func"],
            )
            outputs.append(np.asarray(predictions)[: len(chunk)])
        return np.concatenate(outputs, axis=0).astype(np.float32)


class TorchOracle:
    """The original gReLU PyTorch model. Needs `pip install grelu==1.0.2 torch`."""

    def __init__(self, ckpt_path: Path, batch_size: int = 256):
        import torch

        from .torch_conversion import (SUPPORTED_ORACLE_TYPES, _plain, oracle_activation_name,
                                       read_torch_checkpoint)

        self.torch = torch
        self.name = Path(ckpt_path).stem
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = read_torch_checkpoint(ckpt_path)
        hyper = _plain(checkpoint.get("hyper_parameters", {}))
        model_params, train_params = hyper.get("model_params", {}), hyper.get("train_params", {})

        if model_params.get("model_type") in SUPPORTED_ORACLE_TYPES:
            # Build gReLU's EnformerModel with the same layer names and load the weights
            # directly. (EnformerPretrainedModel would first download Enformer's original
            # weights from the internet, which we do not need because the checkpoint has them.)
            from grelu.model.models import EnformerModel

            state_dict = {name[len("model."):]: tensor for name, tensor in checkpoint["state_dict"].items()
                          if name.startswith("model.")}
            num_blocks = len({name.split(".")[3] for name in state_dict
                              if name.startswith("embedding.transformer_tower.blocks.")})
            head_weight = state_dict["head.channel_transform.conv.layer.weight"]   # (n_tasks, 2 * channels, 1)
            n_tasks, channels = head_weight.shape[0], head_weight.shape[1] // 2
            model = EnformerModel(n_tasks=n_tasks, channels=channels, n_transformers=num_blocks,
                                  crop_len=int(model_params.get("crop_len", 0) or 0),
                                  final_pool_func=model_params.get("final_pool_func", "avg"))
            model.load_state_dict(state_dict)
            activation = oracle_activation_name(train_params)
            self._activation = {"identity": lambda x: x, "sigmoid": torch.sigmoid, "exp": torch.exp,
                                "softmax": lambda x: torch.softmax(x, dim=1)}[activation]
            self.model = model
        else:
            # Any other gReLU model: let gReLU rebuild it the way the authors did.
            from grelu.lightning import LightningModel

            lightning_model = LightningModel.load_from_checkpoint(str(ckpt_path), map_location=self.device)
            self.model = lightning_model.model
            self._activation = lambda x: lightning_model.transform(lightning_model.activation(x))
        self.model = self.model.to(self.device).eval()

    def predict(self, sequences: list) -> np.ndarray:
        torch = self.torch
        tokens = tokenize(sequences)
        outputs = []
        with torch.no_grad():
            for start in range(0, len(tokens), self.batch_size):
                chunk = torch.from_numpy(tokens[start:start + self.batch_size]).long().to(self.device)
                one_hot = torch.nn.functional.one_hot(chunk, num_classes=4).float().transpose(1, 2)
                predictions = self._activation(self.model(one_hot))
                outputs.append(predictions.reshape(predictions.shape[0], predictions.shape[1], -1)
                               .mean(-1).cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32)


def load_oracle(role: str, config: ExperimentConfig, backend=None):
    """role is one of "oracle_finetune", "oracle_eval", "oracle_atac"."""
    if role not in ("oracle_finetune", "oracle_eval", "oracle_atac"):
        raise ValueError(f"unknown oracle role {role!r}")
    backend = backend or config.oracle_backend
    if backend == "jax":
        path = config.paths.weights_dir / JAX_WEIGHT_FILES[role]
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run scripts/01_convert_checkpoints.py first, "
                                    "or use the PyTorch backend (--oracle-backend torch).")
        return JaxOracle(path)
    if backend == "torch":
        return TorchOracle(find_file(config.paths.data_dir, DATA_FILE_NAMES[role]))
    raise ValueError(f"unknown oracle backend {backend!r}")

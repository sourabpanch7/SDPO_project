"""
Friendly wrappers to generate sequences and compute likelihoods in batches,
using every TPU core.
"""

import jax
import numpy as np

from . import devices
from .config import DiffusionConfig, ModelConfig
from .diffusion import log_likelihood, sample


def generate(params: dict, key: jax.Array, num_batches: int, batch_size: int,
             model_config: ModelConfig, diffusion_config: DiffusionConfig) -> np.ndarray:
    """Generate num_batches * batch_size sequences. Returns a NumPy int array (n, 200).

    Upstream generates in batches too (10 x 64 for evaluation, 100 x 100 for labeling).
    Each batch gets its own random key.
    """
    padded = devices.round_up_to_devices(batch_size)
    sharding = devices.batch_sharding()
    params = devices.replicate(params)
    outputs = []
    for batch_key in jax.random.split(key, num_batches):
        tokens = sample(params, batch_key, padded, diffusion_config.sampling_steps,
                        model_config, diffusion_config, sharding=sharding)
        outputs.append(np.asarray(tokens)[:batch_size])
    return np.concatenate(outputs, axis=0)


def likelihoods(params: dict, tokens: np.ndarray, key: jax.Array, num_steps: int,
                model_config: ModelConfig, diffusion_config: DiffusionConfig, batch_size: int = 640) -> np.ndarray:
    """Approximate log-likelihood of each sequence under `params` (see diffusion.log_likelihood)."""
    params = devices.replicate(params)
    batch_size = min(batch_size, len(tokens))   # no point padding 32 sequences up to 640
    padded_size = devices.round_up_to_devices(batch_size)
    results = []
    for index, start in enumerate(range(0, len(tokens), batch_size)):
        chunk = tokens[start:start + batch_size]
        padded = np.zeros((padded_size, chunk.shape[1]), dtype=np.int32)
        padded[: len(chunk)] = chunk
        values = log_likelihood(params, devices.shard_batch(padded), jax.random.fold_in(key, index),
                                num_steps, model_config, diffusion_config)
        results.append(np.asarray(values)[: len(chunk)])
    return np.concatenate(results)

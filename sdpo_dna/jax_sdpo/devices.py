"""
Using all TPU cores.

A Colab TPU usually shows up as several "devices" (for example 8 cores on a
TPU v2-8, or 1 chip on a v5e-1). JAX can split a big batch across them so each
core works on a slice. This is called data parallelism.

We use it where batches are large and evenly divisible:
  * generating sequences (640 or 10,000 at a time),
  * scoring sequences with the oracles.

SDPO training uses small, odd batch sizes from the paper (25, 200, 918) and a tiny
network, so training simply runs on one core. That keeps the training code easy
to read and gives exactly the same maths as the paper.
"""

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def describe_devices() -> str:
    devices = jax.devices()
    kinds = sorted({device.device_kind for device in devices})
    return f"{len(devices)} x {', '.join(kinds)} ({jax.default_backend()})"


def device_count() -> int:
    return jax.device_count()


def _mesh() -> Mesh:
    return Mesh(np.array(jax.devices()), axis_names=("data",))


def batch_sharding():
    """How to split arrays along their first axis over all devices (None if there is only one)."""
    if jax.device_count() == 1:
        return None
    return NamedSharding(_mesh(), PartitionSpec("data"))


def replicate(tree):
    """Put a full copy of the weights on every device (needed before splitting a batch)."""
    if jax.device_count() == 1:
        return jax.device_put(tree)
    return jax.device_put(tree, NamedSharding(_mesh(), PartitionSpec()))


def shard_batch(array):
    """Split an array along its first axis across devices. The first axis must be
    divisible by the number of devices; callers pad their batches to make sure."""
    sharding = batch_sharding()
    if sharding is None:
        return jax.device_put(array)
    if array.shape[0] % jax.device_count() != 0:
        raise ValueError(f"batch of {array.shape[0]} cannot be split over {jax.device_count()} devices")
    return jax.device_put(array, sharding)


def round_up_to_devices(number: int) -> int:
    """Smallest multiple of the device count that is >= number."""
    count = jax.device_count()
    return -(-number // count) * count

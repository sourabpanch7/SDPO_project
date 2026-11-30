"""
The neural network inside the diffusion model ("the backbone").

What it does
------------
Input : a DNA sequence where some positions are hidden (token 4 = mask).
Output: for every position, a score for each of the 5 tokens (A, C, G, T, mask).
        Higher score = the network thinks that letter belongs there.

Architecture (a copy of upstream `models/dnaconv.py`, class CNNModel)
---------------------------------------------------------------------
1. Turn each token into a one-hot vector of length 5.
2. A first convolution turns the 5 channels into 128 channels.
3. 20 residual blocks. Each block:  add time embedding -> LayerNorm -> conv -> ReLU,
   then adds its input back ("residual connection").
   The 20 convolutions are: 4 x (dilation 1), 4 x (dilation 1), 4 x (dilation 4),
   4 x (dilation 16), 4 x (dilation 64). Larger dilation = sees further along the DNA.
4. Two 1x1 convolutions turn 128 channels back into 5 scores per position.

Parameter names copy the PyTorch names, e.g. params["convs"]["7"]["weight"].
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from . import layers
from .config import ModelConfig

# Dilation of each of the 5 convolution types (upstream CNNModel.convs).
DILATIONS = (1, 1, 4, 16, 64)
KERNEL_SIZE = 9


def layer_dilation(layer_index: int, num_cnn_stacks: int) -> int:
    """Dilation used by residual block number `layer_index` (0..19).

    Upstream builds the list as [type0]*4 + [type1]*4 + ... (each type repeated
    `num_cnn_stacks` times in a row), so block i uses type i // num_cnn_stacks.
    """
    return DILATIONS[layer_index // num_cnn_stacks]


def fourier_time_features(time: jnp.ndarray, frequencies: jnp.ndarray) -> jnp.ndarray:
    """GaussianFourierProjection: turn a number t into [sin(2*pi*t*w), cos(2*pi*t*w)].

    `frequencies` are random numbers fixed at creation time and never trained.
    """
    angles = time[:, None] * frequencies[None, :] * 2.0 * np.pi
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


def backbone_forward(params: dict, tokens: jnp.ndarray, time: jnp.ndarray, config: ModelConfig) -> jnp.ndarray:
    """Run the network.

    tokens : (B, L) integers in 0..4  (4 = masked)
    time   : (B,) the noise level. Ignored (set to 0) because the pretrained
             model was trained with time_conditioning = False.
    returns: (B, L, 5) raw scores ("logits") for each token at each position.
    """
    if not config.time_conditioning:
        time = jnp.zeros_like(time)

    one_hot = jax.nn.one_hot(tokens, config.vocab_size, dtype=jnp.float32)   # (B, L, 5)

    # Time embedding: Fourier features -> Linear -> ReLU.  The Fourier frequencies
    # are frozen in upstream (requires_grad=False), so we stop gradients through them.
    frequencies = jax.lax.stop_gradient(params["time_embedder"]["0"]["W"])
    time_embedding = layers.relu(
        layers.linear(params["time_embedder"]["1"], fourier_time_features(time, frequencies))
    )                                                                           # (B, 128)

    features = layers.relu(layers.conv1d(params["linear"], one_hot.transpose(0, 2, 1)))  # (B, 128, L)

    num_layers = 5 * config.num_cnn_stacks
    for i in range(num_layers):
        key = str(i)
        h = features + layers.linear(params["time_layers"][key]["dense"], time_embedding)[:, :, None]
        h = layers.layer_norm(params["norms"][key], h.transpose(0, 2, 1)).transpose(0, 2, 1)
        h = layers.relu(layers.conv1d(params["convs"][key], h, dilation=layer_dilation(i, config.num_cnn_stacks)))
        features = h + features   # residual connection

    features = layers.relu(layers.conv1d(params["final_conv"]["0"], features))
    logits = layers.conv1d(params["final_conv"]["2"], features)               # (B, 5, L)
    return logits.transpose(0, 2, 1)                                          # (B, L, 5)


# ---------------------------------------------------------------------------
# Random initialization (only used by tests; real runs load pretrained weights)
# ---------------------------------------------------------------------------
def _uniform(key, shape, bound):
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


def _init_linear(key, in_features, out_features):
    """PyTorch's default: uniform in [-1/sqrt(in), 1/sqrt(in)]."""
    k1, k2 = jax.random.split(key)
    bound = 1.0 / math.sqrt(in_features)
    return {"weight": _uniform(k1, (out_features, in_features), bound), "bias": _uniform(k2, (out_features,), bound)}


def _init_conv(key, in_channels, out_channels, kernel_size):
    k1, k2 = jax.random.split(key)
    bound = 1.0 / math.sqrt(in_channels * kernel_size)
    return {
        "weight": _uniform(k1, (out_channels, in_channels, kernel_size), bound),
        "bias": _uniform(k2, (out_channels,), bound),
    }


def init_backbone_params(key: jax.Array, config: ModelConfig) -> dict:
    """Create random parameters with the same names and shapes as the pretrained model."""
    hidden, vocab = config.hidden_dim, config.vocab_size
    num_layers = 5 * config.num_cnn_stacks
    keys = iter(jax.random.split(key, 6 + 3 * num_layers))
    return {
        "linear": _init_conv(next(keys), vocab, hidden, KERNEL_SIZE),
        "time_embedder": {
            "0": {"W": jax.random.normal(next(keys), (hidden // 2,)) * 30.0},
            "1": _init_linear(next(keys), hidden, hidden),
        },
        "convs": {str(i): _init_conv(next(keys), hidden, hidden, KERNEL_SIZE) for i in range(num_layers)},
        "time_layers": {str(i): {"dense": _init_linear(next(keys), hidden, hidden)} for i in range(num_layers)},
        "norms": {str(i): {"weight": jnp.ones(hidden), "bias": jnp.zeros(hidden)} for i in range(num_layers)},
        "final_conv": {
            "0": _init_conv(next(keys), hidden, hidden, 1),
            "2": _init_conv(next(keys), hidden, vocab, 1),
        },
    }

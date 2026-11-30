"""
The reward models ("oracles") in JAX.

What an oracle is
-----------------
An oracle is a separate, already-trained neural network that reads a DNA sequence
and predicts a number for it, for example "how strongly does this sequence switch
on genes in liver cells (HepG2)". The paper uses three oracles:
  * finetune oracle : gives rewards to newly generated sequences (Stages 2 and 3),
  * eval oracle     : trained on different data, used only to REPORT results,
  * ATAC oracle     : predicts whether the DNA is "open" (accessible) in a cell.

The authors built them with the gReLU library on top of Enformer, a well-known
DNA model (Avsec et al., 2021). This file re-implements gReLU's Enformer exactly,
in JAX, so the oracles run on a TPU. Weights come from torch_conversion.py.

Architecture, top to bottom (gReLU EnformerTrunk + ConvHead)
------------------------------------------------------------
input one-hot DNA (B, 4, 200)
 -> conv tower : 7 blocks; each halves the length with "attention pooling"
                 200 -> 100 -> 50 -> 25 -> 13 -> 7 -> 4 -> 2
 -> transformer tower : 11 self-attention blocks with relative positions
 -> pointwise conv + GELU : 1536 -> 3072 channels
 -> head : 1x1 conv to n_tasks outputs, then average over the length
 -> activation (none for regression, sigmoid for yes/no classifiers)

Parameter names copy gReLU's PyTorch names, e.g.
params["embedding"]["conv_tower"]["blocks"]["0"]["1"]["norm"]["layer"]["weight"].
"""

import math
from functools import partial

import jax
import jax.numpy as jnp

from . import layers


# ---------------------------------------------------------------------------
# Conv tower pieces
# ---------------------------------------------------------------------------
def attention_pool(params: dict, x: jnp.ndarray, pool_size: int = 2) -> jnp.ndarray:
    """Halve the length by a learned weighted average of each pair of positions.

    x: (B, C, L) -> (B, C, ceil(L / 2)).  (enformer_pytorch AttentionPool)
    If L is odd, one zero position is added at the end and ignored by the softmax.
    """
    batch, channels, length = x.shape
    remainder = length % pool_size
    padded_mask = None
    if remainder > 0:
        # Upstream pads by `remainder` (equal to pool_size - remainder when pool_size is 2).
        x = jnp.pad(x, ((0, 0), (0, 0), (0, remainder)))
        padded_mask = jnp.zeros((batch, 1, length + remainder), dtype=bool).at[:, :, length:].set(True)
    groups = x.shape[-1] // pool_size
    x = x.reshape(batch, channels, groups, pool_size)                       # (B, C, n, p)

    weight = params["to_attn_logits"]["weight"][:, :, 0, 0]                 # 1x1 Conv2d, (C, C)
    logits = jnp.einsum("oc,bcnp->bonp", weight, x)
    if padded_mask is not None:
        mask = padded_mask.reshape(batch, 1, groups, pool_size)
        logits = jnp.where(mask, -jnp.finfo(logits.dtype).max, logits)
    attention = jax.nn.softmax(logits, axis=-1)
    return jnp.sum(x * attention, axis=-1)


def conv_block(params: dict, x: jnp.ndarray, residual: bool, pool: bool) -> jnp.ndarray:
    """gReLU ConvBlock with order "NACDR": BatchNorm -> GELU -> Conv -> (Dropout) -> +residual,
    followed by optional attention pooling. Dropout does nothing at prediction time."""
    block_input = x
    x = layers.batch_norm_inference(params["norm"]["layer"], x)
    x = layers.gelu_enformer(x)
    x = layers.conv1d(params["conv"], x)
    if residual:
        transform = params.get("channel_transform", {}).get("layer")
        x = x + (layers.conv1d(transform, block_input) if transform else block_input)
    if pool:
        x = attention_pool(params["pool"]["layer"], x)
    return x


def conv_tower(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    """EnformerConvTower. Block 0 = stem conv + residual pooled block.
    Blocks 1..6 = width-5 conv block + residual pooled block."""
    blocks = params["blocks"]
    for index in range(len(blocks)):
        block = blocks[str(index)]
        if index == 0:
            x = layers.conv1d(block["0"], x)                                 # plain conv, kernel 15
        else:
            x = conv_block(block["0"], x, residual=False, pool=False)       # kernel 5
        x = conv_block(block["1"], x, residual=True, pool=True)             # kernel 1 + pool
    return x


# ---------------------------------------------------------------------------
# Relative positional encodings (enformer_pytorch get_positional_embed)
# ---------------------------------------------------------------------------
def _features_exponential(distances, num_features, seq_len):
    max_range = math.log(seq_len) / math.log(2.0)
    half_life = 2.0 ** jnp.linspace(3.0, max_range, num_features)
    return jnp.exp(-math.log(2.0) / half_life[None, :] * jnp.abs(distances)[:, None])


def _features_central_mask(distances, num_features, seq_len):
    center_widths = 2.0 ** jnp.arange(1, num_features + 1, dtype=jnp.float32) - 1.0
    return (center_widths[None, :] > jnp.abs(distances)[:, None]).astype(jnp.float32)


def _features_gamma(distances, num_features, seq_len):
    stddev = seq_len / (2 * num_features)
    start_mean = seq_len / num_features
    mean = jnp.linspace(start_mean, seq_len, num_features)[None, :]
    concentration = (mean / stddev) ** 2
    rate = mean / stddev ** 2
    x = jnp.abs(distances.astype(jnp.float32))[:, None]
    log_unnormalized = jax.scipy.special.xlogy(concentration - 1.0, x) - rate * x
    log_normalization = jax.scipy.special.gammaln(concentration) - concentration * jnp.log(rate)
    probabilities = jnp.exp(log_unnormalized - log_normalization) + 1e-8
    return probabilities / jnp.max(probabilities, axis=-1, keepdims=True)


def positional_features(seq_len: int, feature_size: int) -> jnp.ndarray:
    """Describe every relative distance between -(L-1) and L-1 with `feature_size` numbers.

    Three families of features (exponential decay, central mask, gamma bumps), each
    also multiplied by the sign of the distance so left and right can be told apart.
    Returns shape (2L - 1, feature_size).
    """
    if feature_size % 6 != 0:
        raise ValueError("feature size must be divisible by 6")
    distances = jnp.arange(-seq_len + 1, seq_len)
    per_family = feature_size // 6
    embedding = jnp.concatenate(
        [
            _features_exponential(distances, per_family, seq_len),
            _features_central_mask(distances, per_family, seq_len),
            _features_gamma(distances, per_family, seq_len),
        ],
        axis=-1,
    )
    return jnp.concatenate([embedding, jnp.sign(distances)[:, None] * embedding], axis=-1)


def relative_shift(x: jnp.ndarray) -> jnp.ndarray:
    """Re-arrange scores indexed by relative distance into scores indexed by position.

    x: (B, H, L, 2L - 1) -> (B, H, L, L). Same reshape trick as enformer_pytorch.
    """
    x = jnp.concatenate([jnp.zeros_like(x[..., :1]), x], axis=-1)
    batch, heads, t1, t2 = x.shape
    x = x.reshape(batch, heads, t2, t1)[:, :, 1:, :]
    x = x.reshape(batch, heads, t1, t2 - 1)
    return x[..., : (t2 + 1) // 2]


# ---------------------------------------------------------------------------
# Transformer tower
# ---------------------------------------------------------------------------
def multi_head_attention(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    """Self-attention with relative positions (enformer_pytorch Attention, use_tf_gamma=False).

    x: (B, L, C). Each position looks at every other position; how much it looks
    depends on the content (q . k) and on the distance between the two positions.
    """
    batch, length, channels = x.shape
    heads, key_dim = params["rel_content_bias"].shape[1], params["rel_content_bias"].shape[3]
    num_position_features = params["to_rel_k"]["weight"].shape[1]

    def split_heads(t):
        return t.reshape(batch, length, heads, -1).transpose(0, 2, 1, 3)   # (B, H, L, d)

    q = split_heads(layers.linear(params["to_q"], x)) * key_dim ** -0.5
    k = split_heads(layers.linear(params["to_k"], x))
    v = split_heads(layers.linear(params["to_v"], x))

    content_logits = jnp.einsum("bhid,bhjd->bhij", q + params["rel_content_bias"], k)

    positions = positional_features(length, num_position_features)
    relative_keys = layers.linear(params["to_rel_k"], positions)              # (2L-1, H*d)
    relative_keys = relative_keys.reshape(-1, heads, key_dim).transpose(1, 0, 2)
    relative_logits = jnp.einsum("bhid,hjd->bhij", q + params["rel_pos_bias"], relative_keys)
    relative_logits = relative_shift(relative_logits)

    attention = jax.nn.softmax(content_logits + relative_logits, axis=-1)
    out = jnp.einsum("bhij,bhjd->bhid", attention, v)
    out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return layers.linear(params["to_out"], out)


def transformer_block(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    """LayerNorm -> attention -> add;  then LayerNorm -> Linear -> ReLU -> Linear -> add."""
    attended = multi_head_attention(params["mha"], layers.layer_norm(params["norm"]["layer"], x))
    x = x + attended

    ffn = params["ffn"]
    h = layers.layer_norm(ffn["dense1"]["norm"]["layer"], x)
    h = layers.relu(layers.linear(ffn["dense1"]["linear"], h))
    h = layers.linear(ffn["dense2"]["linear"], h)
    return x + h


# ---------------------------------------------------------------------------
# Whole oracle
# ---------------------------------------------------------------------------
def _apply_activation(x: jnp.ndarray, activation: str) -> jnp.ndarray:
    if activation == "identity":
        return x
    if activation == "sigmoid":
        return jax.nn.sigmoid(x)
    if activation == "exp":
        return jnp.exp(x)
    if activation == "softmax":
        return jax.nn.softmax(x, axis=1)
    raise ValueError(f"unknown activation {activation!r}")


@partial(jax.jit, static_argnames=("activation", "crop_len", "final_pool_func"))
def enformer_forward(params: dict, one_hot: jnp.ndarray, activation: str = "identity",
                     crop_len: int = 0, final_pool_func: str = "avg") -> jnp.ndarray:
    """Predict with a gReLU Enformer oracle.

    one_hot: (B, 4, L) float, channels in the order A, C, G, T.
    returns: (B, n_tasks) predictions (the length axis is averaged away).
    """
    embedding = params["embedding"]
    x = conv_tower(embedding["conv_tower"], one_hot)                         # (B, 1536, 2)

    x = x.transpose(0, 2, 1)                                                 # (B, L, C)
    blocks = embedding["transformer_tower"]["blocks"]
    for index in range(len(blocks)):
        x = transformer_block(blocks[str(index)], x)
    x = x.transpose(0, 2, 1)                                                 # (B, C, L)

    x = conv_block(embedding["pointwise_conv"], x, residual=False, pool=False)
    x = layers.gelu_enformer(x)
    if crop_len > 0:
        x = x[:, :, crop_len:-crop_len]

    x = layers.conv1d(params["head"]["channel_transform"]["conv"]["layer"], x)   # (B, n_tasks, L)
    if final_pool_func == "avg":
        x = jnp.mean(x, axis=-1)
    elif final_pool_func == "max":
        x = jnp.max(x, axis=-1)
    x = _apply_activation(x, activation)
    return x

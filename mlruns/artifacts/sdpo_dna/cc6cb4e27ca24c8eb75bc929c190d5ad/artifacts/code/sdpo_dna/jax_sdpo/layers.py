"""
The basic neural-network building blocks, written as plain JAX functions.

Why plain functions?
--------------------
In JAX a layer is just a function:  output = layer(parameters, input).
The parameters are a Python dictionary of arrays, for example
    {"weight": array of shape (out, in), "bias": array of shape (out,)}

We keep the SAME shapes and names as PyTorch. That way the authors' pretrained
PyTorch weights can be copied into JAX without any reshuffling, and you can
compare a JAX layer with its PyTorch twin line by line.

Shape conventions (same as PyTorch)
-----------------------------------
* "B" = batch size, "C" = channels (features), "L" = sequence length.
* Convolutions take inputs shaped (B, C, L).
* Linear layers and LayerNorm work on the LAST axis.
"""

import jax
import jax.numpy as jnp


def linear(params: dict, x: jnp.ndarray) -> jnp.ndarray:
    """PyTorch nn.Linear:  y = x @ W^T + b.   W has shape (out_features, in_features)."""
    y = x @ params["weight"].T
    if "bias" in params:
        y = y + params["bias"]
    return y


def conv1d(params: dict, x: jnp.ndarray, dilation: int = 1) -> jnp.ndarray:
    """PyTorch nn.Conv1d with "same" padding (output length = input length).

    x      : (B, C_in, L)
    weight : (C_out, C_in, kernel_size)
    output : (B, C_out, L)

    "Dilation" means the kernel looks at positions that are `dilation` apart,
    so a kernel of size 9 with dilation 4 covers 33 positions.
    """
    weight = params["weight"]
    kernel_size = weight.shape[-1]
    if kernel_size % 2 != 1:
        raise ValueError("only odd kernel sizes are used in this project")
    pad = dilation * (kernel_size - 1) // 2
    y = jax.lax.conv_general_dilated(
        x,
        weight,
        window_strides=(1,),
        padding=[(pad, pad)],
        rhs_dilation=(dilation,),
        dimension_numbers=("NCH", "OIH", "NCH"),
    )
    if "bias" in params:
        y = y + params["bias"][None, :, None]
    return y


def layer_norm(params: dict, x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    """PyTorch nn.LayerNorm over the last axis: subtract the mean, divide by the std."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    normalized = (x - mean) / jnp.sqrt(variance + eps)
    return normalized * params["weight"] + params["bias"]


def batch_norm_inference(params: dict, x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    """PyTorch nn.BatchNorm1d in evaluation mode, for inputs shaped (B, C, L).

    In evaluation mode BatchNorm uses the average statistics it stored during
    training (`running_mean`, `running_var`), not the statistics of the batch.
    We only ever use the oracles for prediction, so this is all we need.
    """
    mean = params["running_mean"][None, :, None]
    variance = params["running_var"][None, :, None]
    scale = params["weight"][None, :, None]
    shift = params["bias"][None, :, None]
    return (x - mean) / jnp.sqrt(variance + eps) * scale + shift


def relu(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.maximum(x, 0.0)


def gelu_enformer(x: jnp.ndarray) -> jnp.ndarray:
    """The fast GELU approximation used by Enformer: sigmoid(1.702 * x) * x."""
    return jax.nn.sigmoid(1.702 * x) * x

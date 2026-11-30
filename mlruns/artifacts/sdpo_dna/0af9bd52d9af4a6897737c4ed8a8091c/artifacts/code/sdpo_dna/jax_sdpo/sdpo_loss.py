"""
The SDPO loss (paper Eq. 9-11), in plain words.

We have a batch of N DNA sequences, each with a reward r (its HepG2 activity).

1. "Target" distribution: softmax(r). Sequences with high reward get a big share.
2. "Model" distribution: softmax(g), where for each sequence
       g = beta * (log p_model(x) - log p_reference(x))       (the "implicit reward")
   Here log p is the per-sequence quantity from diffusion.sequence_loss (with a
   minus sign, because sequence_loss is a NEGATIVE log-likelihood).
3. Loss = KL( softmax(r) || softmax(g) )
        = sum_i softmax(r)_i * (log softmax(r)_i - log softmax(g)_i)

Minimising this pushes the model to raise the likelihood of high-reward sequences
MORE than the frozen reference model does. beta controls how strongly.

Both models see the same time t for each sequence. The reference model is never
trained (its parameters get no gradient).
"""

import jax
import jax.numpy as jnp

from .config import DiffusionConfig, ModelConfig
from .diffusion import sample_training_times, sequence_loss


def sdpo_loss_from_scores(rewards: jnp.ndarray, model_nll: jnp.ndarray, reference_nll: jnp.ndarray,
                          beta: float) -> jnp.ndarray:
    """The loss once we already have per-sequence numbers (upstream generator='rkl').

    rewards, model_nll, reference_nll : shape (N,)
    """
    implicit_reward = -beta * (model_nll - reference_nll)
    log_target = jax.nn.log_softmax(rewards)
    log_model = jax.nn.log_softmax(implicit_reward)
    return jnp.sum(jnp.exp(log_target) * (log_target - log_model))


def sdpo_loss(params: dict, reference_params: dict, tokens: jnp.ndarray, rewards: jnp.ndarray,
              key: jax.Array, beta: float, model_config: ModelConfig, diffusion_config: DiffusionConfig,
              share_mask: bool) -> jnp.ndarray:
    """Full SDPO loss for one batch (upstream DiffusionSDPO.training_step).

    tokens  : (N, 200) clean sequences
    rewards : (N,)     their rewards
    share_mask : if False (upstream behaviour) the model and the reference model
                 hide different random letters; if True they hide the same ones.
    """
    time_key, model_mask_key, reference_mask_key = jax.random.split(key, 3)
    if share_mask:
        reference_mask_key = model_mask_key

    t = sample_training_times(time_key, tokens.shape[0], diffusion_config)
    model_nll = sequence_loss(params, tokens, t, model_mask_key, model_config, diffusion_config)
    reference_nll = sequence_loss(reference_params, tokens, t, reference_mask_key, model_config, diffusion_config)
    reference_nll = jax.lax.stop_gradient(reference_nll)
    return sdpo_loss_from_scores(rewards.astype(jnp.float32), model_nll, reference_nll, beta)

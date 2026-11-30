"""
Masked discrete diffusion, explained simply.

The idea
--------
* "Noising" (forward process): take a real DNA sequence and hide (mask) each
  letter at random. At time t = 0 nothing is hidden; at time t = 1 everything is.
* "Denoising" (reverse process): the network looks at a partly hidden sequence and
  guesses the hidden letters. Starting from a fully hidden sequence and revealing
  letters step by step produces a brand-new DNA sequence.

This file contains:
  * the noise schedule (how many letters are hidden at time t),
  * `model_log_probs`  : the network output turned into proper probabilities,
  * `sequence_loss`    : the per-sequence term SDPO needs (paper Eq. 11),
  * `sample`           : generate new sequences,
  * `log_likelihood`   : estimate how likely a sequence is under a model.

Everything copies upstream `diffusion_gosai_update.py` and `sdpo_gosai.py`.
"""

from functools import partial

import jax
import jax.numpy as jnp

from .config import DiffusionConfig, ModelConfig
from .diffusion_model import backbone_forward

# Upstream uses -1,000,000 as "minus infinity" for impossible tokens.
NEG_INFINITY = -1_000_000.0


# ---------------------------------------------------------------------------
# Noise schedule (upstream noise_schedule.LogLinearNoise)
# ---------------------------------------------------------------------------
def total_noise(t: jnp.ndarray, eps: float) -> jnp.ndarray:
    """sigma(t) = -log(1 - (1 - eps) * t).  Grows from 0 (t=0) to about 6.9 (t=1)."""
    return -jnp.log1p(-(1.0 - eps) * t)


def noise_rate(t: jnp.ndarray, eps: float) -> jnp.ndarray:
    """d sigma / dt = (1 - eps) / (1 - (1 - eps) * t)."""
    return (1.0 - eps) / (1.0 - (1.0 - eps) * t)


def mask_probability(sigma: jnp.ndarray) -> jnp.ndarray:
    """Chance that a letter is hidden: 1 - exp(-sigma) = (1 - eps) * t."""
    return 1.0 - jnp.exp(-sigma)


# ---------------------------------------------------------------------------
# From network scores to probabilities ("SUBS parameterization")
# ---------------------------------------------------------------------------
def subs_parameterization(logits: jnp.ndarray, tokens: jnp.ndarray, mask_token: int) -> jnp.ndarray:
    """Turn raw scores into log-probabilities with two common-sense rules:

    1. The clean sequence never contains the mask token, so its probability is ~0.
    2. If a letter is NOT hidden, we already know it: probability 1 for that letter.

    logits : (B, L, 5)    tokens : (B, L)    returns log-probabilities (B, L, 5)
    """
    logits = logits.at[:, :, mask_token].add(NEG_INFINITY)
    logits = logits - jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)

    is_visible = tokens != mask_token                                       # (B, L)
    known_letter = jax.nn.one_hot(tokens, logits.shape[-1], dtype=jnp.bool_)
    visible_log_probs = jnp.where(known_letter, 0.0, NEG_INFINITY)
    return jnp.where(is_visible[:, :, None], visible_log_probs, logits)


def model_log_probs(params: dict, tokens: jnp.ndarray, sigma: jnp.ndarray, model_config: ModelConfig) -> jnp.ndarray:
    """log p(clean letter | partly hidden sequence) for every position. Shape (B, L, 5)."""
    logits = backbone_forward(params, tokens, sigma, model_config)
    return subs_parameterization(logits, tokens, model_config.mask_token)


# ---------------------------------------------------------------------------
# Forward (noising) process
# ---------------------------------------------------------------------------
def hide_letters(key: jax.Array, tokens: jnp.ndarray, hide_probability: jnp.ndarray, mask_token: int) -> jnp.ndarray:
    """q(x_t | x_0): hide each letter independently with the given probability.

    hide_probability has shape (B, 1) so each sequence can have its own level.
    """
    should_hide = jax.random.uniform(key, tokens.shape) < hide_probability
    return jnp.where(should_hide, mask_token, tokens)


def sample_training_times(key: jax.Array, batch_size: int, config: DiffusionConfig) -> jnp.ndarray:
    """Draw one time t per sequence in (t_min, 1].

    With antithetic sampling the times are spread evenly: one per slice of [0, 1),
    so a batch always covers easy (few hidden) and hard (many hidden) cases.
    """
    u = jax.random.uniform(key, (batch_size,))
    if config.antithetic_sampling:
        offsets = jnp.arange(batch_size) / batch_size
        u = (u / batch_size + offsets) % 1.0
    return (1.0 - config.training_t_min) * u + config.training_t_min


# ---------------------------------------------------------------------------
# The quantity SDPO compares between the model and the reference model
# ---------------------------------------------------------------------------
def sequence_loss(params: dict, clean_tokens: jnp.ndarray, t: jnp.ndarray, key: jax.Array,
                  model_config: ModelConfig, diffusion_config: DiffusionConfig) -> jnp.ndarray:
    """Weighted negative log-likelihood of each clean sequence at time t.

    Steps (upstream sdpo_gosai._forward_pass_diffusion_t and _loss_t):
      1. hide letters with probability (1 - eps) * t,
      2. ask the network how likely the true letter is at every position,
      3. weight by  dsigma / (exp(sigma) - 1)  which equals 1 / t for this schedule
         (this is the 1 / w(t) factor of paper Eq. 11),
      4. average over the 200 positions.

    Visible letters contribute 0 because their log-probability is exactly 0.
    Returns one number per sequence, shape (B,). Lower = the model likes it more.
    """
    eps = diffusion_config.noise_eps
    sigma = total_noise(t, eps)
    rate = noise_rate(t, eps)
    noisy_tokens = hide_letters(key, clean_tokens, mask_probability(sigma)[:, None], model_config.mask_token)

    log_probs = model_log_probs(params, noisy_tokens, sigma, model_config)
    log_prob_of_truth = jnp.take_along_axis(log_probs, clean_tokens[:, :, None], axis=-1)[:, :, 0]

    weight = rate / jnp.expm1(sigma)
    per_position = -log_prob_of_truth * weight[:, None]
    return jnp.mean(per_position, axis=-1)


# ---------------------------------------------------------------------------
# Generating new sequences (upstream Diffusion._sample with the "ddpm" sampler)
# ---------------------------------------------------------------------------
def _sample_categorical(key: jax.Array, unnormalized_probs: jnp.ndarray) -> jnp.ndarray:
    """Pick one token per position with chance proportional to `unnormalized_probs`.

    Same trick as upstream: divide by exponential noise and take the largest.
    """
    u = jax.random.uniform(key, unnormalized_probs.shape)
    exponential_noise = 1e-10 - jnp.log(u + 1e-10)
    return jnp.argmax(unnormalized_probs / exponential_noise, axis=-1)


@partial(jax.jit, static_argnames=("num_samples", "num_steps", "model_config", "diffusion_config", "sharding"))
def sample(params: dict, key: jax.Array, num_samples: int, num_steps: int,
           model_config: ModelConfig, diffusion_config: DiffusionConfig, sharding=None) -> jnp.ndarray:
    """Generate `num_samples` new DNA sequences. Returns integers (num_samples, 200).

    1. Start with every position hidden.
    2. Walk time from 1 down to ~0 in `num_steps` steps. At each step, every hidden
       position is revealed with the right probability, using the network's guess.
    3. Final clean-up: fill any position that is still hidden with the most likely letter.

    `sharding` (optional) splits the batch over several TPU cores; see devices.py.
    Use generation.generate() instead of calling this directly; it handles that for you.
    """
    eps_t = diffusion_config.sampling_t_min
    noise_eps = diffusion_config.noise_eps
    mask_token = model_config.mask_token
    times = jnp.linspace(1.0, eps_t, num_steps + 1)
    dt = (1.0 - eps_t) / num_steps

    tokens = jnp.full((num_samples, model_config.sequence_length), mask_token, dtype=jnp.int32)
    if sharding is not None:
        tokens = jax.lax.with_sharding_constraint(tokens, sharding)

    def one_step(tokens, step_inputs):
        t, step_key = step_inputs
        t_batch = jnp.full((num_samples,), t)
        sigma_t = total_noise(t_batch, noise_eps)
        sigma_s = total_noise(t_batch - dt, noise_eps)
        hide_now = mask_probability(sigma_t)[:, None, None]
        hide_next = mask_probability(sigma_s)[:, None, None]

        probs = jnp.exp(model_log_probs(params, tokens, sigma_t, model_config))
        # Chance to reveal letter v: p(v) * (hide_now - hide_next); chance to stay hidden: hide_next.
        reveal_or_stay = probs * (hide_now - hide_next)
        reveal_or_stay = reveal_or_stay.at[:, :, mask_token].set(hide_next[:, :, 0])
        proposal = _sample_categorical(step_key, reveal_or_stay)

        already_visible = tokens != mask_token
        return jnp.where(already_visible, tokens, proposal), None

    step_keys = jax.random.split(key, num_steps)
    tokens, _ = jax.lax.scan(one_step, tokens, (times[:num_steps], step_keys))

    # Noise removal: pick the most likely real letter (A/C/G/T) everywhere.
    sigma_final = total_noise(jnp.full((num_samples,), times[-1]), noise_eps)
    log_probs = model_log_probs(params, tokens, sigma_final, model_config)
    return jnp.argmax(log_probs[:, :, :model_config.num_bases], axis=-1)


# ---------------------------------------------------------------------------
# How likely is a sequence? (upstream Diffusion.get_likelihood)
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("num_steps", "model_config", "diffusion_config"))
def log_likelihood(params: dict, clean_tokens: jnp.ndarray, key: jax.Array, num_steps: int,
                   model_config: ModelConfig, diffusion_config: DiffusionConfig) -> jnp.ndarray:
    """Approximate log p(sequence) under the model (the paper's "App-Log-Lik").

    For each of `num_steps` time points we hide letters at random and add up how
    well the model predicts them, weighted by how many letters get revealed between
    neighbouring time points. Returns one number per sequence (higher = more likely).
    The upstream default uses a single random draw (n_samples=1); so do we.
    The evaluation always scores with the PRETRAINED model, as upstream does.
    """
    eps_t = 1e-5
    noise_eps = diffusion_config.noise_eps
    times = jnp.linspace(1.0, eps_t, num_steps + 1)
    dt = (1.0 - eps_t) / num_steps
    batch = clean_tokens.shape[0]

    def one_step(total, step_inputs):
        t, step_key = step_inputs
        t_batch = jnp.full((batch,), t)
        sigma_t = total_noise(t_batch, noise_eps)
        sigma_s = total_noise(t_batch - dt, noise_eps)
        hide_t = mask_probability(sigma_t)[:, None]
        hide_s = mask_probability(sigma_s)[:, None]
        multiplier = (hide_t - hide_s) / hide_t

        noisy = hide_letters(step_key, clean_tokens, hide_t, model_config.mask_token)
        log_probs = model_log_probs(params, noisy, sigma_t, model_config)
        log_prob_of_truth = jnp.take_along_axis(log_probs, clean_tokens[:, :, None], axis=-1)[:, :, 0]
        return total + jnp.sum(log_prob_of_truth * multiplier, axis=-1), None

    step_keys = jax.random.split(key, num_steps)
    total, _ = jax.lax.scan(one_step, jnp.zeros(batch), (times[:num_steps], step_keys))
    return total

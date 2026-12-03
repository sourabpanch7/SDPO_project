"""
Fast checks that need only JAX (no data download, no PyTorch).

Run from the sdpo_jax folder:   python -m pytest tests -q
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sdpo_dna.jax_sdpo import checkpoints
from sdpo_dna.jax_sdpo.config import DiffusionConfig, ExperimentConfig, ModelConfig, Paths, StageConfig, TrainConfig
from sdpo_dna.jax_sdpo.data import DnaDataset, detokenize, epoch_batches, tokenize
from sdpo_dna.jax_sdpo.diffusion import (log_likelihood, mask_probability, noise_rate, sample, sequence_loss,
                            subs_parameterization, total_noise)
from sdpo_dna.jax_sdpo.diffusion_model import init_backbone_params
from sdpo_dna.jax_sdpo.sdpo_loss import sdpo_loss, sdpo_loss_from_scores
from sdpo_dna.jax_sdpo.training import train_stage

TINY_MODEL = ModelConfig(sequence_length=24, hidden_dim=16, num_cnn_stacks=1)
DIFFUSION = DiffusionConfig(sampling_steps=8)


def tiny_params(seed=0):
    return init_backbone_params(jax.random.PRNGKey(seed), TINY_MODEL)


def test_tokenize_round_trip():
    sequences = ["ACGTACGT", "TTTTAAAA"]
    tokens = tokenize(sequences)
    assert tokens.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3], [3, 3, 3, 3, 0, 0, 0, 0]]
    assert detokenize(tokens) == sequences
    with pytest.raises(ValueError):
        tokenize(["ACGN"])


def test_noise_schedule_weight_is_one_over_t():
    t = jnp.linspace(0.01, 1.0, 50)
    sigma = total_noise(t, 1e-3)
    np.testing.assert_allclose(mask_probability(sigma), (1 - 1e-3) * t, rtol=1e-5)
    np.testing.assert_allclose(noise_rate(t, 1e-3) / jnp.expm1(sigma), 1.0 / t, rtol=1e-4)


def test_subs_parameterization_rules():
    logits = jax.random.normal(jax.random.PRNGKey(0), (2, 5, 5))
    tokens = jnp.array([[0, 4, 2, 4, 3], [4, 4, 4, 4, 4]])
    log_probs = subs_parameterization(logits, tokens, mask_token=4)
    probs = jnp.exp(log_probs)
    # Visible letters are certain; hidden ones never predict the mask token.
    assert float(probs[0, 0, 0]) == 1.0 and float(probs[0, 2, 2]) == 1.0
    assert float(jnp.max(probs[:, :, 4])) < 1e-6
    np.testing.assert_allclose(jnp.sum(probs, axis=-1), 1.0, rtol=1e-5)


def test_sampler_returns_valid_dna():
    tokens = sample(tiny_params(), jax.random.PRNGKey(1), 6, 8, TINY_MODEL, DIFFUSION)
    assert tokens.shape == (6, 24)
    assert int(tokens.min()) >= 0 and int(tokens.max()) <= 3


def test_log_likelihood_is_finite_and_negative():
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 4, (5, 24)))
    values = log_likelihood(tiny_params(), tokens, jax.random.PRNGKey(2), 8, TINY_MODEL, DIFFUSION)
    assert values.shape == (5,)
    assert bool(jnp.all(jnp.isfinite(values))) and bool(jnp.all(values < 0))


def test_sequence_loss_shape():
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 4, (7, 24)))
    t = jnp.full((7,), 0.5)
    values = sequence_loss(tiny_params(), tokens, t, jax.random.PRNGKey(3), TINY_MODEL, DIFFUSION)
    assert values.shape == (7,) and bool(jnp.all(values >= 0))


def test_loss_formula_matches_cross_entropy_form():
    """Paper Eq. 9: sum softmax(r) * (log softmax(r) - log softmax(g)), with g = -beta (nll - ref_nll)."""
    rng = np.random.default_rng(0)
    rewards, model_nll, reference_nll = (jnp.asarray(rng.normal(size=10)) for _ in range(3))
    beta = 0.7
    g = -beta * (model_nll - reference_nll)
    target = np.exp(rewards) / np.exp(rewards).sum()
    expected = np.sum(target * (np.log(target) - (g - np.log(np.exp(g).sum()))))
    np.testing.assert_allclose(sdpo_loss_from_scores(rewards, model_nll, reference_nll, beta), expected, rtol=1e-5)


def test_identical_models_with_shared_mask_give_uniform_model_distribution():
    params = tiny_params()
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 4, (8, 24)))
    rewards = jnp.zeros(8)
    loss = sdpo_loss(params, params, tokens, rewards, jax.random.PRNGKey(0), 0.5, TINY_MODEL, DIFFUSION, True)
    # Equal rewards and an untrained model -> both distributions are uniform -> loss 0.
    assert abs(float(loss)) < 1e-6


def test_reference_model_gets_no_gradient():
    params, reference = tiny_params(0), tiny_params(1)
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 4, (8, 24)))
    rewards = jnp.arange(8.0)
    grads = jax.grad(sdpo_loss, argnums=1)(params, reference, tokens, rewards, jax.random.PRNGKey(0),
                                           0.5, TINY_MODEL, DIFFUSION, False)
    assert all(float(jnp.max(jnp.abs(g))) == 0.0 for g in jax.tree_util.tree_leaves(grads))


def test_frozen_fourier_frequencies_do_not_train():
    params = tiny_params()
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, 4, (8, 24)))
    grads = jax.grad(sdpo_loss)(params, tiny_params(1), tokens, jnp.arange(8.0), jax.random.PRNGKey(0),
                                0.5, TINY_MODEL, DIFFUSION, False)
    assert float(jnp.max(jnp.abs(grads["time_embedder"]["0"]["W"]))) == 0.0


def test_epoch_batches_cover_everything_and_are_repeatable():
    first = epoch_batches(103, 25, epoch=2, seed=0)
    again = epoch_batches(103, 25, epoch=2, seed=0)
    assert [len(b) for b in first] == [25, 25, 25, 25, 3]
    assert sorted(np.concatenate(first).tolist()) == list(range(103))
    assert all((a == b).all() for a, b in zip(first, again))


def _toy_config(tmp_path, **train_changes):
    train = replace(TrainConfig(), log_every_steps=2, checkpoint_every_steps=3, **train_changes)
    return ExperimentConfig(paths=Paths(root=tmp_path), model=TINY_MODEL, diffusion=DIFFUSION, train=train)


def _toy_dataset(num_sequences=40):
    tokens = np.random.default_rng(0).integers(0, 4, (num_sequences, 24)).astype(np.int8)
    # Reward = share of the letter A, so there is something to learn.
    hepg2 = (tokens == 0).mean(axis=1) * 5.0
    activities = np.stack([hepg2, hepg2, hepg2], axis=1).astype(np.float64)
    return DnaDataset(tokens=tokens, activities=activities)


def test_training_runs_and_saves(tmp_path):
    config = _toy_config(tmp_path)
    stage = StageConfig(stage=1, beta=0.5, batch_size=8, epochs=2, learning_rate=1e-3, num_relabeled_samples=0)
    params = tiny_params()
    state = train_stage(params, params, _toy_dataset(), stage, config, tmp_path / "run")
    assert state.global_step == 10
    saved = checkpoints.load_params(tmp_path / "run" / "final_params.pkl")
    changed = jax.tree_util.tree_map(lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)))), saved, params)
    assert max(jax.tree_util.tree_leaves(changed)) > 0


def test_resume_gives_identical_weights(tmp_path):
    """An interrupted run that resumes must end with exactly the same weights."""
    stage = StageConfig(stage=1, beta=0.5, batch_size=8, epochs=3, learning_rate=1e-3, num_relabeled_samples=0)
    params = tiny_params()
    data = _toy_dataset()

    straight = train_stage(params, params, data, stage, _toy_config(tmp_path), tmp_path / "straight")

    short = replace(stage, epochs=1)
    train_stage(params, params, data, short, _toy_config(tmp_path), tmp_path / "resumed")
    resumed = train_stage(params, params, data, stage, _toy_config(tmp_path), tmp_path / "resumed")

    for a, b in zip(jax.tree_util.tree_leaves(straight.params), jax.tree_util.tree_leaves(resumed.params)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-7)


def test_zero_grad_bug_mode_changes_training(tmp_path):
    stage = StageConfig(stage=2, beta=0.5, batch_size=8, epochs=1, learning_rate=1e-3, num_relabeled_samples=0)
    params = tiny_params()
    data = _toy_dataset()
    normal = train_stage(params, params, data, stage, _toy_config(tmp_path), tmp_path / "normal")
    buggy = train_stage(params, params, data, stage,
                        _toy_config(tmp_path, reproduce_missing_zero_grad_bug=True), tmp_path / "buggy")
    difference = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                     for a, b in zip(jax.tree_util.tree_leaves(normal.params), jax.tree_util.tree_leaves(buggy.params)))
    assert difference > 0
"""
The SDPO training loop.

One step is:
  1. take a batch of sequences and their rewards,
  2. compute the SDPO loss (sdpo_loss.py),
  3. compute the gradient of the loss with respect to the model weights,
  4. clip the gradient so it is never too large,
  5. let AdamW update the weights.

This mirrors upstream `finetune_sdpo.py`, which does the same five things with
PyTorch. Our version also saves a checkpoint every so often, so a Colab
disconnect costs you minutes, not hours.

Why a single device?
--------------------
The paper's batch sizes are small and odd (25, 200, 918) and the network is tiny
(about 3 million numbers), so splitting a batch over 8 TPU cores would not help and
would change the arithmetic. Generation and oracle scoring, which are the slow
parts, DO use all cores (see devices.py).
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import checkpoints
from .config import DiffusionConfig, ExperimentConfig, ModelConfig, StageConfig
from .data import DnaDataset, epoch_batches
from .sdpo_loss import sdpo_loss


def global_norm(tree) -> jnp.ndarray:
    """Total size of all gradients: sqrt(sum of squares of every number)."""
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in jax.tree_util.tree_leaves(tree)))


def build_optimizer(stage: StageConfig, config: ExperimentConfig) -> optax.GradientTransformation:
    """AdamW with gradient clipping, matching upstream's optimizer settings.

    optax.clip_by_global_norm is the same operation as PyTorch's clip_grad_norm_:
    if the total size of all gradients is above the limit, scale them all down.
    """
    train = config.train
    return optax.chain(
        optax.clip_by_global_norm(train.max_grad_norm),
        optax.adamw(learning_rate=stage.learning_rate, b1=train.adam_beta1, b2=train.adam_beta2,
                    eps=train.adam_eps, weight_decay=train.weight_decay),
    )


def make_train_step(optimizer, stage: StageConfig,
                    model_config: ModelConfig, diffusion_config: DiffusionConfig, share_mask: bool,
                    accumulate_gradients: bool = False, max_grad_norm: float = 1.0):
    """Build the compiled function that performs one optimizer step.

    `jax.jit` compiles the function the first time it runs (which takes a few
    seconds) and then runs it fast. `accumulate_gradients=True` reproduces the
    missing-zero_grad bug in the authors' Stage 2/3 script; leave it off.
    """

    @jax.jit
    def train_step(params, optimizer_state, carried_gradients, reference_params,
                   all_tokens, all_rewards, batch_indices, key):
        # Pick this batch out of the full dataset, which already lives on the TPU.
        tokens = all_tokens[batch_indices].astype(jnp.int32)
        rewards = all_rewards[batch_indices]

        loss, gradients = jax.value_and_grad(sdpo_loss)(
            params, reference_params, tokens, rewards, key, stage.beta,
            model_config, diffusion_config, share_mask,
        )
        if accumulate_gradients:
            # PyTorch without zero_grad(): new gradients are ADDED to the old ones, and
            # clip_grad_norm_ clips that sum in place, so the clipped sum is carried on.
            gradients = jax.tree_util.tree_map(jnp.add, carried_gradients, gradients)
            norm = global_norm(gradients)
            scale = jnp.minimum(1.0, max_grad_norm / (norm + 1e-6))
            gradients = jax.tree_util.tree_map(lambda g: g * scale, gradients)
            carried_gradients = gradients
        updates, optimizer_state = optimizer.update(gradients, optimizer_state, params)
        params = optax.apply_updates(params, updates)
        grad_norm = global_norm(gradients)
        return params, optimizer_state, carried_gradients, loss, grad_norm

    return train_step


@dataclass
class TrainingState:
    """Everything needed to continue an interrupted run."""

    params: dict
    optimizer_state: object
    carried_gradients: object
    epoch: int = 0
    step_in_epoch: int = 0
    global_step: int = 0


def _state_path(run_dir: Path) -> Path:
    return Path(run_dir) / "training_state.pkl"


def save_state(run_dir: Path, state: TrainingState, stage: StageConfig) -> None:
    checkpoints.save(_state_path(run_dir), {
        "params": state.params,
        "optimizer_state": state.optimizer_state,
        "carried_gradients": state.carried_gradients,
        "epoch": state.epoch,
        "step_in_epoch": state.step_in_epoch,
        "global_step": state.global_step,
        "stage": asdict(stage),
    })


def load_state(run_dir: Path) -> Optional[TrainingState]:
    path = _state_path(run_dir)
    if not path.is_file():
        return None
    data = checkpoints.load(path)
    print(f"Resuming from epoch {data['epoch']}, step {data['global_step']}")
    return TrainingState(
        params=jax.tree_util.tree_map(jnp.asarray, data["params"]),
        optimizer_state=jax.tree_util.tree_map(jnp.asarray, data["optimizer_state"]),
        carried_gradients=jax.tree_util.tree_map(jnp.asarray, data["carried_gradients"]),
        epoch=data["epoch"], step_in_epoch=data["step_in_epoch"], global_step=data["global_step"],
    )


def train_stage(initial_params: dict, reference_params: dict, dataset: DnaDataset, stage: StageConfig,
                config: ExperimentConfig, run_dir: Path, resume: bool = True) -> TrainingState:
    """Run one SDPO stage from start to finish (or continue an interrupted one)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_config = config.train

    optimizer = build_optimizer(stage, config)
    state = load_state(run_dir) if resume else None
    if state is None:
        params = jax.tree_util.tree_map(jnp.asarray, initial_params)
        state = TrainingState(
            params=params,
            optimizer_state=optimizer.init(params),
            carried_gradients=jax.tree_util.tree_map(jnp.zeros_like, params),
        )

    reference_params = jax.tree_util.tree_map(jnp.asarray, reference_params)
    train_step = make_train_step(optimizer, stage, config.model, config.diffusion,
                                 train_config.share_mask_between_model_and_reference,
                                 train_config.reproduce_missing_zero_grad_bug, train_config.max_grad_norm)

    # Copy the whole dataset to the TPU once (735k x 200 letters is only ~150 MB as int8).
    tokens_on_device = jax.device_put(dataset.tokens.astype(np.int8))
    rewards_on_device = jax.device_put(dataset.rewards.astype(np.float32))
    steps_per_epoch = -(-len(dataset) // stage.batch_size)
    total_steps = steps_per_epoch * stage.epochs

    print(f"\nStage {stage.stage}: beta={stage.beta}, N={stage.batch_size}, "
          f"epochs={stage.epochs}, lr={stage.learning_rate}")
    print(f"{len(dataset):,} sequences -> {steps_per_epoch:,} steps per epoch, {total_steps:,} steps in total")

    started = time.perf_counter()
    steps_this_session = 0
    recent_losses = []   # kept on the TPU; reading them every step would slow training down
    for epoch in range(state.epoch, stage.epochs):
        batches = epoch_batches(len(dataset), stage.batch_size, epoch, train_config.seed)
        start_index = state.step_in_epoch if epoch == state.epoch else 0
        for step_in_epoch in range(start_index, len(batches)):
            key = jax.random.fold_in(jax.random.PRNGKey(train_config.seed), state.global_step)
            (state.params, state.optimizer_state, state.carried_gradients,
             loss, grad_norm) = train_step(
                state.params, state.optimizer_state, state.carried_gradients, reference_params,
                tokens_on_device, rewards_on_device, jnp.asarray(batches[step_in_epoch]), key,
            )
            state.global_step += 1
            state.step_in_epoch = step_in_epoch + 1
            steps_this_session += 1
            recent_losses.append(loss)

            if state.global_step % train_config.log_every_steps == 0:
                mean_loss = float(jnp.mean(jnp.stack(recent_losses)))
                recent_losses = []
                if not np.isfinite(mean_loss):
                    raise FloatingPointError(
                        f"loss became {mean_loss} before step {state.global_step}. Training stopped "
                        "(the last saved checkpoint is still fine). Try a larger beta or a smaller learning rate."
                    )
                elapsed = time.perf_counter() - started
                print(f"  epoch {epoch + 1} | step {state.global_step:,}/{total_steps:,} | "
                      f"loss {mean_loss:.4f} | grad norm {float(grad_norm):.3f} | "
                      f"{steps_this_session / elapsed:.1f} steps/s")
            if state.global_step % train_config.checkpoint_every_steps == 0:
                save_state(run_dir, state, stage)

        state.epoch = epoch + 1
        state.step_in_epoch = 0
        if recent_losses and not np.isfinite(float(jnp.mean(jnp.stack(recent_losses)))):
            raise FloatingPointError(f"loss became non-finite during epoch {epoch + 1}; training stopped.")
        save_state(run_dir, state, stage)
        print(f"  finished epoch {epoch + 1}/{stage.epochs}")

    checkpoints.save(run_dir / "final_params.pkl",
                     {"params": state.params, "meta": {"kind": "diffusion", "stage": asdict(stage)}})
    print(f"Stage {stage.stage} done in {(time.perf_counter() - started) / 60:.1f} minutes. "
          f"Weights saved to {run_dir / 'final_params.pkl'}")
    return state

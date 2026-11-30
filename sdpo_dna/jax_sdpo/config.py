"""
All settings for the SDPO DNA experiment live in this one file.

How to read this file
---------------------
A "dataclass" is just a Python class that holds named values. For example,
`ModelConfig().hidden_dim` is 128. You can change any value when you create the
object: `ModelConfig(hidden_dim=64)`.

Where the numbers come from
---------------------------
* "paper"    = the ICLR 2026 paper, Appendix B.1, Table 5.
* "upstream" = the authors' PyTorch code (github.com/hanjq17/discrete-diffusion-sdpo,
               folder SDPO_dna, commit f244b97). When the paper does not say
               something, we copy what the authors' code does, because the code is
               what produced the paper's numbers.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# 1. The diffusion model (the network that generates DNA)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    # DNA has 4 letters: A, C, G, T. They become the numbers 0, 1, 2, 3.
    num_bases: int = 4
    # A 5th "letter" means "this position is hidden (masked)". Its number is 4.
    mask_token: int = 4
    # Every sequence in the dataset is exactly 200 letters long.   (upstream)
    sequence_length: int = 200
    # Width of the convolutional network.                         (upstream dnaconv.yaml)
    hidden_dim: int = 128
    # The network repeats each of its 5 convolution types this many times,
    # so it has 5 * 4 = 20 convolution layers in total.           (upstream dnaconv.yaml)
    num_cnn_stacks: int = 4
    # The pretrained model was trained WITHOUT telling the network the time step.
    # Upstream sets `time_conditioning: False`, so the time input is always zero.
    time_conditioning: bool = False

    @property
    def vocab_size(self) -> int:
        """Number of token types the network sees: 4 bases + 1 mask = 5."""
        return self.num_bases + 1


# ---------------------------------------------------------------------------
# 2. The noise schedule and the sampler
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DiffusionConfig:
    # Log-linear schedule: at time t (between 0 and 1) a position is masked with
    # probability (1 - noise_eps) * t.                            (upstream noise/loglinear.yaml)
    noise_eps: float = 1e-3
    # During training, t is drawn between `training_t_min` and 1.  (upstream training.sampling_eps)
    training_t_min: float = 1e-3
    # Number of denoising steps used to generate one sequence.     (upstream sampling.steps)
    sampling_steps: int = 128
    # The sampler walks time from 1 down to this small number.     (upstream _sample eps)
    sampling_t_min: float = 1e-5
    # Spread training times evenly across the batch (less noisy).  (upstream antithetic_sampling)
    antithetic_sampling: bool = True


# ---------------------------------------------------------------------------
# 3. One SDPO training stage (paper Table 5)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageConfig:
    stage: int
    # beta controls how far the model may move away from the pretrained model.
    # Small beta = chase the reward harder; large beta = stay close to pretrained.
    beta: float
    # N in the paper = number of sequences compared with each other in one loss.
    # In the code this is simply the batch size (upstream calls it K).
    batch_size: int
    epochs: int
    learning_rate: float
    # 0 for Stage 1 (train on the original dataset with its measured activity).
    # 10,000 for Stages 2 and 3 (generate new sequences and score them with the oracle).
    num_relabeled_samples: int


# The exact settings from paper Appendix B.1, Table 5.
PAPER_STAGES = {
    1: StageConfig(stage=1, beta=0.92, batch_size=25, epochs=10, learning_rate=9e-5, num_relabeled_samples=0),
    2: StageConfig(stage=2, beta=0.4, batch_size=200, epochs=2, learning_rate=1e-5, num_relabeled_samples=10_000),
    3: StageConfig(stage=3, beta=0.064, batch_size=918, epochs=2, learning_rate=7.4e-6, num_relabeled_samples=10_000),
}

# The defaults in the authors' script `finetune_sdpo.py` (NOT the paper settings).
UPSTREAM_SCRIPT_DEFAULTS = StageConfig(
    stage=1, beta=0.5, batch_size=2000, epochs=2, learning_rate=1e-5, num_relabeled_samples=0
)


# ---------------------------------------------------------------------------
# 4. Optimizer and training-loop settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    # AdamW settings.                                             (upstream finetune_sdpo.py)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    # Gradients are rescaled so their total size is at most 1.0.  (upstream trainer.gradient_clip_val)
    max_grad_norm: float = 1.0

    # In the authors' code, the trained model and the frozen reference model hide
    # DIFFERENT random positions of the same sequence (each one calls the masking
    # function separately). The paper's equation uses the SAME hidden positions.
    # False = do what the code did (this is what produced the paper's numbers).
    # True  = do what the equation says.
    share_mask_between_model_and_reference: bool = False

    # The authors' Stage 2/3 script (`sdpo_retrain.py`) forgets to reset the
    # gradients between steps, so they keep adding up. Stage 1 does not have this
    # bug. False = correct behaviour. True = copy the bug exactly.
    reproduce_missing_zero_grad_bug: bool = False

    # How often to print the loss and to save a resumable checkpoint (in steps).
    log_every_steps: int = 1_000
    checkpoint_every_steps: int = 10_000


# ---------------------------------------------------------------------------
# 5. Evaluation settings                                       (upstream eval.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalConfig:
    # 10 batches of 64 sequences = 640 generated sequences, as in the paper.
    num_sample_batches: int = 10
    samples_per_batch: int = 64
    # Steps used to estimate the log-likelihood of a sequence (App-Log-Lik).
    likelihood_steps: int = 128
    # A sequence counts as "accessible" when the ATAC oracle says > 0.5.
    atac_threshold: float = 0.5
    # Which ATAC output column to use (upstream uses column 1 = HepG2).
    atac_column: int = 1
    # 3-mer correlation is measured against the top 0.1% most active sequences.
    top_quantile: float = 0.999


# ---------------------------------------------------------------------------
# 6. Where files live
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    """
    All file locations. `root` is the one folder that holds everything,
    for example a folder on Google Drive. Every other path is inside it.
    """

    root: Path = Path("sdpo_runs")

    def __post_init__(self):
        # Accept a plain string too, e.g. Paths(root="/content/drive/MyDrive/sdpo_runs").
        object.__setattr__(self, "root", Path(self.root))

    # Downloaded authors' data package (DRAKES_data.zip is unpacked here).
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    # Converted JAX weights (.pkl files) are written here.
    @property
    def weights_dir(self) -> Path:
        return self.root / "jax_weights"

    # One sub-folder per training run.
    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"


# Names of the files inside the authors' data package. We search for them by
# name, so it does not matter which sub-folder the zip puts them in.
DATA_FILE_NAMES = {
    "train_csv": "gosai_all.csv",                 # 735,156 sequences with measured activity
    "pretrained": "pretrained.ckpt",              # pretrained diffusion model (PyTorch)
    "oracle_finetune": "reward_oracle_ft.ckpt",   # reward used to LABEL new sequences
    "oracle_eval": "reward_oracle_eval.ckpt",     # reward used to REPORT results
    "oracle_atac": "binary_atac_cell_lines.ckpt", # chromatin accessibility classifier
}

# Names of the converted JAX weight files.
JAX_WEIGHT_FILES = {
    "pretrained": "pretrained_diffusion.pkl",
    "oracle_finetune": "oracle_finetune.pkl",
    "oracle_eval": "oracle_eval.pkl",
    "oracle_atac": "oracle_atac.pkl",
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything together. Scripts create one of these and pass it around."""

    paths: Paths = field(default_factory=Paths)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    # Which implementation scores sequences: "jax" (default) or "torch".
    oracle_backend: str = "jax"


def make_config(root: str, seed: int = 0, oracle_backend: str = "jax", **train_overrides) -> ExperimentConfig:
    """Small helper so scripts can build a config in one line."""
    if oracle_backend not in ("jax", "torch"):
        raise ValueError(f"oracle_backend must be 'jax' or 'torch', got {oracle_backend!r}")
    train = replace(TrainConfig(), seed=seed, **train_overrides)
    return ExperimentConfig(paths=Paths(root=Path(root)), train=train, oracle_backend=oracle_backend)


def stage_config(stage: int, beta: Optional[float] = None, batch_size: Optional[int] = None,
                 epochs: Optional[int] = None, learning_rate: Optional[float] = None,
                 num_relabeled_samples: Optional[int] = None) -> StageConfig:
    """Return the paper settings for a stage, optionally changing some of them."""
    if stage not in PAPER_STAGES:
        raise ValueError(f"stage must be 1, 2 or 3, got {stage}")
    if stage == 1 and num_relabeled_samples:
        raise ValueError("Stage 1 trains on the original dataset; it does not generate new samples")
    changes = {
        name: value
        for name, value in (("beta", beta), ("batch_size", batch_size), ("epochs", epochs),
                            ("learning_rate", learning_rate), ("num_relabeled_samples", num_relabeled_samples))
        if value is not None
    }
    return replace(PAPER_STAGES[stage], **changes)

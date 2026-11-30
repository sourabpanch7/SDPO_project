"""
The paper's full recipe (Appendix B.1), as a few readable functions.

    Stage 1: train on the original 735k sequences, reward = measured HepG2 activity.
    Stage 2: generate 10,000 sequences with the Stage 1 model, score them with the
             FINETUNE oracle, train on them (starting from the Stage 1 weights).
    Stage 3: same as Stage 2, starting from the Stage 2 model.
    In all stages the reference model is the ORIGINAL pretrained model.

Each stage writes into its own folder:
    <root>/runs/seed<seed>/stage<k>/
        training_state.pkl   resumable progress
        final_params.pkl     the trained weights
        labeled_data.csv     (stages 2 and 3) the generated, scored sequences
        stage<k>_metrics.json / stage<k>_sequences.txt   evaluation results
"""

import json
from pathlib import Path

import jax
import numpy as np

from . import checkpoints
from .config import DATA_FILE_NAMES, JAX_WEIGHT_FILES, ExperimentConfig, StageConfig
from .data import DnaDataset, detokenize, find_file, load_csv, save_csv
from .evaluation import evaluate, print_metrics, save_results
from .generation import generate
from .metrics import top_sequences
from .oracles import load_oracle
from .training import train_stage


def run_dir(config: ExperimentConfig, stage: int) -> Path:
    return config.paths.runs_dir / f"seed{config.train.seed}" / f"stage{stage}"


def load_pretrained_params(config: ExperimentConfig) -> dict:
    path = config.paths.weights_dir / JAX_WEIGHT_FILES["pretrained"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run scripts/01_convert_checkpoints.py first.")
    return checkpoints.load_params(path)


def load_training_data(config: ExperimentConfig, max_rows=None) -> DnaDataset:
    return load_csv(find_file(config.paths.data_dir, DATA_FILE_NAMES["train_csv"]), max_rows=max_rows)


def stage_weights(config: ExperimentConfig, stage: int) -> dict:
    """Weights at the END of a stage (stage 0 = the pretrained model)."""
    if stage == 0:
        return load_pretrained_params(config)
    path = run_dir(config, stage) / "final_params.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Stage {stage} has not finished yet ({path} is missing).")
    return checkpoints.load_params(path)


def make_relabeled_dataset(params: dict, stage: StageConfig, config: ExperimentConfig, folder: Path) -> DnaDataset:
    """Stages 2 and 3: generate new sequences and let the FINETUNE oracle score them.

    Upstream gen_data.py makes 100 batches of 100 sequences = 10,000.
    The CSV is reused if it already exists (so a restarted run does not redo it).
    """
    csv_path = Path(folder) / "labeled_data.csv"
    if csv_path.is_file():
        print(f"Reusing existing labeled data {csv_path}")
        return load_csv(csv_path)

    batch_size = 100
    num_batches = -(-stage.num_relabeled_samples // batch_size)
    key = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), 1000 + stage.stage)
    print(f"Generating {num_batches * batch_size:,} sequences for Stage {stage.stage} ...")
    tokens = generate(params, key, num_batches, batch_size, config.model, config.diffusion)
    sequences = detokenize(tokens)

    print("Labeling them with the finetune oracle ...")
    oracle = load_oracle("oracle_finetune", config)
    activities = oracle.predict(sequences)
    del oracle
    save_csv(csv_path, sequences, activities)
    return DnaDataset(tokens=tokens.astype(np.int8), activities=activities.astype(np.float64))


class Evaluator:
    """Loads the evaluation oracles once and evaluates any set of weights."""

    def __init__(self, config: ExperimentConfig, training_data: DnaDataset = None):
        self.config = config
        data = training_data if training_data is not None else load_training_data(config)
        self.top_sequences = top_sequences(data, config.eval.top_quantile)
        print(f"Top {100 * (1 - config.eval.top_quantile):.1f}% reference set: {len(self.top_sequences)} sequences")
        self.pretrained = load_pretrained_params(config)
        self.eval_oracle = load_oracle("oracle_eval", config)
        self.atac_oracle = load_oracle("oracle_atac", config)

    def __call__(self, params: dict, name: str, folder: Path, with_jaspar: bool = False) -> dict:
        key = jax.random.fold_in(jax.random.PRNGKey(self.config.train.seed), 2000)
        result, sequences = evaluate(params, self.pretrained, self.eval_oracle, self.atac_oracle,
                                     self.top_sequences, self.config, key, with_jaspar=with_jaspar)
        print_metrics(name, result)
        save_results(folder, name, result, sequences)
        return result


def run_stage(stage: StageConfig, config: ExperimentConfig, training_data: DnaDataset = None) -> Path:
    """Train one stage. Returns the folder with its results."""
    folder = run_dir(config, stage.stage)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stage_config.json").write_text(json.dumps({**stage.__dict__, "seed": config.train.seed}, indent=2))

    reference = load_pretrained_params(config)
    start = stage_weights(config, stage.stage - 1)
    if stage.num_relabeled_samples == 0:
        dataset = training_data if training_data is not None else load_training_data(config)
    else:
        dataset = make_relabeled_dataset(start, stage, config, folder)

    train_stage(start, reference, dataset, stage, config, folder)
    return folder

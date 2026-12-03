"""
Evaluate a diffusion model the same way as the paper (upstream eval.eval_model):

1. generate 640 sequences (10 batches of 64, 128 denoising steps each),
2. score them with the EVAL activity oracle and the ATAC oracle,
3. compare their 3-mers with the top 0.1% real sequences,
4. compute their log-likelihood under the PRETRAINED model.
"""

import json
from pathlib import Path

import jax

from . import metrics
from .config import ExperimentConfig
from .data import detokenize
from .generation import generate, likelihoods


def evaluate(params: dict, pretrained_params: dict, eval_oracle, atac_oracle, top_sequences: list,
             config: ExperimentConfig, key: jax.Array, with_jaspar: bool = False) -> tuple:
    """Return (metrics dictionary, list of generated sequences)."""
    sample_key, likelihood_key = jax.random.split(key)
    eval_config = config.eval

    print(f"Generating {eval_config.num_sample_batches * eval_config.samples_per_batch} sequences ...")
    tokens = generate(params, sample_key, eval_config.num_sample_batches, eval_config.samples_per_batch,
                      config.model, config.diffusion)
    sequences = detokenize(tokens)

    print("Scoring with the evaluation oracle and the ATAC oracle ...")
    activity = eval_oracle.predict(sequences)
    atac = atac_oracle.predict(sequences)

    print("Computing log-likelihoods under the pretrained model ...")
    log_liks = likelihoods(pretrained_params, tokens, likelihood_key, eval_config.likelihood_steps,
                           config.model, config.diffusion)

    jaspar = metrics.jaspar_correlation(top_sequences, sequences) if with_jaspar else None
    result = metrics.summarize(
        activity, atac, log_liks,
        kmer_corr=metrics.kmer_correlation(top_sequences, sequences),
        atac_threshold=eval_config.atac_threshold,
        atac_column=eval_config.atac_column,
        jaspar_corr=jaspar,
    )
    return result, sequences


def print_metrics(name: str, result: dict) -> None:
    """Show our numbers next to the paper's."""
    paper_key = "pretrained" if "pretrained" in name.lower() else "sdpo"
    paper = metrics.PAPER_TABLE_1[paper_key]
    print(f"\n=== {name} ({result['num_sequences']} sequences) ===")
    print(f"{'metric':<24}{'ours':>12}{'paper (' + paper_key + ')':>22}")
    for metric_name in ("pred_activity_median", "atac_acc_percent", "kmer3_corr", "jaspar_corr", "app_log_lik_median"):
        ours = result.get(metric_name)
        ours_text = "not run" if ours is None else f"{ours:.3f}"
        print(f"{metric_name:<24}{ours_text:>12}{paper[metric_name]:>22}")


def save_results(folder: Path, name: str, result: dict, sequences: list) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_metrics.json").write_text(json.dumps(result, indent=2))
    (folder / f"{name}_sequences.txt").write_text("\n".join(sequences) + "\n")
    print(f"Saved metrics and sequences to {folder}")

"""BL-017 Tier-0 diagnostics (notebook cell 32).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import itertools
import math
import random
import statistics
from datetime import datetime, timezone
from typing import Any, Optional

from .reward import _finite, IMP_BASES, IMP_SCHEMA_VERSION, ImprovementError


IMP_DIAG_KMER = 3
IMP_DIAG_ENTROPY_KMER = 6
IMP_DIAG_IDENTITY_SAMPLE = 200


def kmer_counts(sequences: Any, k: int) -> dict:
    """Count every k-mer over a set of sequences. Positions with a base outside ACGT are skipped."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ImprovementError("no_samples", f"k must be a positive integer, got {k!r}")
    counts: dict = {}
    for sequence in sequences:
        for start in range(len(sequence) - k + 1):
            piece = sequence[start : start + k]
            if all(base in IMP_BASES for base in piece):
                counts[piece] = counts.get(piece, 0) + 1
    return counts


def kmer_frequencies(sequences: Any, k: int) -> dict:
    """k-mer counts as a distribution over all 4**k k-mers, so two sets are directly comparable."""
    counts = kmer_counts(sequences, k)
    total = sum(counts.values())
    if total == 0:
        raise ImprovementError("no_samples", f"no {k}-mers over {IMP_BASES} were found")
    keys = ["".join(item) for item in itertools.product(IMP_BASES, repeat=k)]
    return {key: counts.get(key, 0) / total for key in keys}


def pearson(left: Any, right: Any) -> Optional[float]:
    """Pearson correlation, or None when either series is constant and the correlation is undefined."""
    xs = [_finite(value, "reward_invalid", "a correlation input") for value in left]
    ys = [_finite(value, "reward_invalid", "a correlation input") for value in right]
    if len(xs) != len(ys) or len(xs) < 2:
        raise ImprovementError("no_samples", f"correlation needs two equal series of at least 2 values, got {len(xs)} and {len(ys)}")
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    dx = [value - mean_x for value in xs]
    dy = [value - mean_y for value in ys]
    denominator = math.sqrt(sum(value * value for value in dx)) * math.sqrt(sum(value * value for value in dy))
    if denominator == 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / denominator


def kmer_correlation(generated: Any, natural: Any, k: int = IMP_DIAG_KMER) -> Optional[float]:
    """The reported 3-mer metric: correlation of k-mer frequencies against a natural reference set."""
    left = kmer_frequencies(generated, k)
    right = kmer_frequencies(natural, k)
    keys = sorted(left)
    return pearson([left[key] for key in keys], [right[key] for key in keys])


def duplicate_rate(sequences: Any) -> float:
    """The share of sequences that are an exact copy of one already seen. Reward hacking shows up here first."""
    items = list(sequences)
    if not items:
        raise ImprovementError("no_samples", "no sequences to check for duplicates")
    return 1 - len(set(items)) / len(items)


def identity(left: str, right: str) -> float:
    """Share of positions that match, over the shorter length."""
    width = min(len(left), len(right))
    if width == 0:
        raise ImprovementError("no_samples", "cannot compare an empty sequence")
    return sum(1 for a, b in zip(left[:width], right[:width]) if a == b) / width


def max_pairwise_identity(sequences: Any, *, sample: int = IMP_DIAG_IDENTITY_SAMPLE, rng: Any = None) -> float:
    """The closest pair among a capped random subset, so the scan stays linear in the evaluation size."""
    items = list(sequences)
    if len(items) < 2:
        raise ImprovementError("no_samples", "at least two sequences are needed for a pairwise identity")
    if len(items) > sample:
        picker = rng or random.Random(0)
        items = picker.sample(items, sample)
    return max(identity(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items)))


def kmer_entropy(sequences: Any, k: int = IMP_DIAG_ENTROPY_KMER) -> float:
    """Shannon entropy of the k-mer distribution in bits. A collapse to a few motifs shows up as a drop."""
    frequencies = [value for value in kmer_frequencies(sequences, k).values() if value > 0]
    return -sum(value * math.log2(value) for value in frequencies)


def motif_copies(sequences: Any, motif: str) -> dict:
    """How many times one motif is packed into each sequence, counting overlaps."""
    if not motif or any(base not in IMP_BASES for base in motif):
        raise ImprovementError("no_samples", f"a motif must be a non-empty string over {IMP_BASES}, got {motif!r}")
    counts = []
    for sequence in sequences:
        found, start = 0, 0
        while True:
            start = sequence.find(motif, start)
            if start < 0:
                break
            found += 1
            start += 1
        counts.append(found)
    if not counts:
        raise ImprovementError("no_samples", "no sequences to count a motif in")
    return {"motif": motif, "mean": statistics.fmean(counts), "median": statistics.median(counts), "max": max(counts)}


def top_fraction_overlap(left: Any, right: Any, fraction: float = 0.1) -> float:
    """Share of the top slice by one score that is also in the top slice by the other."""
    xs, ys = list(left), list(right)
    if len(xs) != len(ys) or not xs:
        raise ImprovementError("no_samples", "two equal, non-empty score series are needed")
    if not 0 < fraction <= 1:
        raise ImprovementError("no_samples", f"fraction must be in (0, 1], got {fraction}")
    size = max(1, int(len(xs) * fraction))
    top_left = set(sorted(range(len(xs)), key=lambda index: xs[index], reverse=True)[:size])
    top_right = set(sorted(range(len(ys)), key=lambda index: ys[index], reverse=True)[:size])
    return len(top_left & top_right) / size


def oracle_agreement(finetuning_scores: Any, evaluation_scores: Any) -> dict:
    """H1 in two numbers: do the two oracles rank sequences alike, and do their top slices overlap?

    A high fine-tuning score with no evaluation score behind it is the transfer gap A1 and A3 target.
    """
    return {
        "pearson": pearson(finetuning_scores, evaluation_scores),
        "top_decile_overlap": top_fraction_overlap(finetuning_scores, evaluation_scores, 0.1),
        "count": len(list(finetuning_scores)),
    }


def diagnostics_report(
    sequences: Any,
    *,
    natural: Any = None,
    finetuning_scores: Any = None,
    evaluation_scores: Any = None,
    logliks: Any = None,
    motif: Optional[str] = None,
    rng: Any = None,
) -> dict:
    """The Tier-0 panel: run it before any training session and let it choose which hypothesis to spend on."""
    items = list(sequences)
    if not items:
        raise ImprovementError("no_samples", "no sequences to diagnose")
    report: dict = {
        "schema_version": IMP_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(items),
        "duplicate_rate": duplicate_rate(items),
        "max_pairwise_identity": max_pairwise_identity(items, rng=rng) if len(items) > 1 else None,
        "kmer_entropy_bits": kmer_entropy(items),
        "kmer3_corr_vs_natural": None,
        "motif": None,
        "oracle_agreement": None,
        "reward_vs_loglik": None,
    }
    if natural:
        report["kmer3_corr_vs_natural"] = kmer_correlation(items, natural)
        report["kmer_entropy_bits_natural"] = kmer_entropy(list(natural))
    if motif:
        report["motif"] = motif_copies(items, motif)
    if finetuning_scores is not None and evaluation_scores is not None:
        report["oracle_agreement"] = oracle_agreement(finetuning_scores, evaluation_scores)
    if finetuning_scores is not None and logliks is not None:
        report["reward_vs_loglik"] = {"pearson": pearson(finetuning_scores, logliks)}
    return report


def format_diagnostics(report: Any) -> str:
    """One short block: the four Tier-0 readings and what each would mean."""
    lines = [f"Tier-0 diagnostics over {report['count']} sequences"]
    lines.append(f"  duplicate rate        {report['duplicate_rate']:.3f}  (a rising rate is mode collapse)")
    if report["max_pairwise_identity"] is not None:
        lines.append(f"  max pairwise identity {report['max_pairwise_identity']:.3f}")
    lines.append(f"  {IMP_DIAG_ENTROPY_KMER}-mer entropy        {report['kmer_entropy_bits']:.3f} bits")
    if report.get("kmer_entropy_bits_natural") is not None:
        lines.append(f"  the same, natural     {report['kmer_entropy_bits_natural']:.3f} bits")
    if report["kmer3_corr_vs_natural"] is not None:
        lines.append(f"  3-mer correlation     {report['kmer3_corr_vs_natural']:.4f}")
    if report["motif"]:
        motif = report["motif"]
        lines.append(f"  motif {motif['motif']:<10}      mean {motif['mean']:.2f}, median {motif['median']:.1f}, max {motif['max']}")
    if report["oracle_agreement"]:
        agreement = report["oracle_agreement"]
        value = "undefined" if agreement["pearson"] is None else f"{agreement['pearson']:.3f}"
        lines.append(f"  oracle agreement      r = {value}, top-decile overlap {agreement['top_decile_overlap']:.2f} (H1)")
    if report["reward_vs_loglik"] and report["reward_vs_loglik"]["pearson"] is not None:
        lines.append(f"  reward against ELBO   r = {report['reward_vs_loglik']['pearson']:.3f} (H2)")
    return "\n".join(lines)

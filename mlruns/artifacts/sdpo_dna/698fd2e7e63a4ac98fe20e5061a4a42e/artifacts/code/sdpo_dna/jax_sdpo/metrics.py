"""
The numbers reported in paper Table 1, computed exactly as in upstream eval.py.

* Pred-Activity (median) : median HepG2 activity predicted by the EVAL oracle.
* ATAC-Acc (%)           : share of sequences the ATAC oracle calls accessible (> 0.5).
* 3-mer Corr             : Pearson correlation between 3-letter-word counts of the
                           generated sequences and of the top 0.1% most active real ones.
* App-Log-Lik (median)   : median log-likelihood under the PRETRAINED model
                           (how "natural" the sequences look).
* JASPAR Corr            : correlation of transcription-factor motif counts. Needs the
                           gReLU library (PyTorch side), so it is optional here.

The paper's "Entropy" column is not computed by the authors' released code and its
exact definition is not given, so we do not report it.
"""

from collections import Counter

import numpy as np
from scipy.stats import pearsonr

from .data import DnaDataset, detokenize


def count_kmers(sequences: list, k: int = 3) -> Counter:
    """Count every k-letter word in every sequence (e.g. "ACG", "CGT", ...)."""
    counts = Counter()
    for sequence in sequences:
        for start in range(len(sequence) - k + 1):
            counts[sequence[start:start + k]] += 1
    return counts


def top_sequences(dataset: DnaDataset, quantile: float = 0.999) -> list:
    """Real sequences whose measured HepG2 activity is above the given quantile
    (upstream oracle.cal_highexp_kmers: strictly greater than np.quantile)."""
    threshold = np.quantile(dataset.rewards, quantile)
    return detokenize(dataset.tokens[dataset.rewards > threshold])


def kmer_correlation(reference_sequences: list, generated_sequences: list, k: int = 3) -> float:
    """Upstream eval.compare_kmer: reference counts are rescaled to the number of
    generated sequences, then correlated over all k-mers seen in either set."""
    reference = count_kmers(reference_sequences, k)
    generated = count_kmers(generated_sequences, k)
    scale = len(generated_sequences) / len(reference_sequences)
    all_kmers = sorted(set(reference) | set(generated))
    generated_counts = np.array([generated.get(kmer, 0) for kmer in all_kmers], dtype=np.float64)
    reference_counts = np.array([reference.get(kmer, 0) * scale for kmer in all_kmers], dtype=np.float64)
    return float(pearsonr(generated_counts, reference_counts)[0])


def jaspar_correlation(reference_sequences: list, generated_sequences: list):
    """Spearman correlation of JASPAR motif counts (upstream eval.py with jaspar=True).
    Returns None when the gReLU library is not installed."""
    try:
        import pandas as pd
        from grelu.interpret.motifs import scan_sequences
    except ImportError:
        return None
    top_counts = scan_sequences(reference_sequences, "jaspar")["motif"].value_counts()
    generated_counts = scan_sequences(generated_sequences, "jaspar")["motif"].value_counts()
    table = pd.concat([top_counts, generated_counts], axis=1)
    table.columns = ["top_data", "generated"]
    return float(table.corr(method="spearman").loc["top_data", "generated"])


def summarize(activity_predictions: np.ndarray, atac_predictions: np.ndarray, log_likelihoods: np.ndarray,
              kmer_corr: float, atac_threshold: float = 0.5, atac_column: int = 1, jaspar_corr=None) -> dict:
    """Collect all metrics in one dictionary (values comparable to paper Table 1)."""
    hepg2 = activity_predictions[:, 0]
    accessible = atac_predictions[:, atac_column] > atac_threshold
    return {
        "num_sequences": int(len(hepg2)),
        "pred_activity_median": float(np.median(hepg2)),
        "pred_activity_mean": float(np.mean(hepg2)),
        "atac_acc_percent": float(100.0 * np.mean(accessible)),
        "kmer3_corr": float(kmer_corr),
        "jaspar_corr": None if jaspar_corr is None else float(jaspar_corr),
        "app_log_lik_median": float(np.median(log_likelihoods)),
        "app_log_lik_mean": float(np.mean(log_likelihoods)),
    }


# Paper Table 1 values, for side-by-side comparison in reports.
PAPER_TABLE_1 = {
    "pretrained": {"pred_activity_median": 0.17, "atac_acc_percent": 1.5, "kmer3_corr": -0.061,
                   "jaspar_corr": 0.249, "app_log_lik_median": -261},
    "sdpo": {"pred_activity_median": 6.30, "atac_acc_percent": 94.8, "kmer3_corr": 0.900,
             "jaspar_corr": 0.936, "app_log_lik_median": -246},
}

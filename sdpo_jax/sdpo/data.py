"""
Reading DNA data and turning letters into numbers.

Computers cannot learn from letters directly, so every DNA letter becomes a number:
    A -> 0,  C -> 1,  G -> 2,  T -> 3
(and the special "masked" symbol is 4, see config.ModelConfig.mask_token).

A dataset is stored as two NumPy arrays:
    tokens  : shape (number_of_sequences, 200), small integers 0..3
    rewards : shape (number_of_sequences,), the HepG2 activity of each sequence
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# Same letter order as the authors' code (dataloader_gosai.DNA_ALPHABET).
DNA_LETTERS = "ACGT"
LETTER_TO_NUMBER = {letter: number for number, letter in enumerate(DNA_LETTERS)}

# The three activity columns in the dataset. SDPO only uses "hepg2" as the reward.
ACTIVITY_COLUMNS = ("hepg2", "k562", "sknsh")


def tokenize(sequences: Iterable[str]) -> np.ndarray:
    """Turn a list of DNA strings into a 2-D array of numbers.

    Example: ["ACGT", "TTAA"] -> [[0, 1, 2, 3], [3, 3, 0, 0]]
    """
    sequences = list(sequences)
    if not sequences:
        return np.zeros((0, 0), dtype=np.int32)
    # Fast trick: read the raw bytes of all strings at once, then look each byte up.
    lookup = np.full(256, -1, dtype=np.int32)
    for letter, number in LETTER_TO_NUMBER.items():
        lookup[ord(letter)] = number
    length = len(sequences[0])
    joined = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    if joined.size != length * len(sequences):
        raise ValueError("all sequences must have the same length")
    tokens = lookup[joined].reshape(len(sequences), length)
    if (tokens < 0).any():
        raise ValueError("sequences may only contain the letters A, C, G and T")
    return tokens


def detokenize(tokens: np.ndarray) -> list:
    """Turn a 2-D array of numbers back into DNA strings (the opposite of tokenize)."""
    letters = np.array(list(DNA_LETTERS))
    return ["".join(row) for row in letters[np.asarray(tokens)]]


@dataclass
class DnaDataset:
    """Sequences (as numbers) plus their activity values."""

    tokens: np.ndarray       # (num_sequences, 200) int8
    activities: np.ndarray   # (num_sequences, 3) float64: hepg2, k562, sknsh

    @property
    def rewards(self) -> np.ndarray:
        """The SDPO reward is the HepG2 activity (column 0), exactly like upstream."""
        return self.activities[:, 0]

    def __len__(self) -> int:
        return self.tokens.shape[0]


def load_csv(path: Path, max_rows: Optional[int] = None) -> DnaDataset:
    """Load a CSV with columns seq, hepg2, k562, sknsh (the authors' format).

    The full training file has 735,156 rows. Loading it takes about a minute and
    uses roughly 1 GB of memory.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"data file not found: {path}")
    frame = pd.read_csv(path, usecols=["seq", *ACTIVITY_COLUMNS], nrows=max_rows)
    tokens = tokenize(frame["seq"].tolist()).astype(np.int8)
    # float64 like upstream, so the "top 0.1%" threshold matches exactly.
    activities = frame[list(ACTIVITY_COLUMNS)].to_numpy(dtype=np.float64)
    print(f"Loaded {len(frame):,} sequences of length {tokens.shape[1]} from {path.name}")
    return DnaDataset(tokens=tokens, activities=activities)


def save_csv(path: Path, sequences: list, activities: np.ndarray) -> None:
    """Save generated sequences and their oracle scores in the authors' CSV format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"seq": sequences})
    for column_index, name in enumerate(ACTIVITY_COLUMNS):
        frame[name] = activities[:, column_index]
    frame.to_csv(path, index=True)
    print(f"Saved {len(frame):,} labeled sequences to {path}")


def epoch_batches(num_items: int, batch_size: int, epoch: int, seed: int) -> list:
    """Shuffle the dataset for one epoch and cut it into batches of indices.

    The shuffle depends only on (seed, epoch), so a run that is interrupted and
    resumed sees exactly the same batches. Like the authors' PyTorch DataLoader,
    the last batch may be smaller than `batch_size` (it is not dropped).
    """
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(num_items)
    return [order[start:start + batch_size] for start in range(0, num_items, batch_size)]


def find_file(search_root: Path, file_name: str) -> Path:
    """Find a file by name anywhere under `search_root` (the zip layout may vary)."""
    search_root = Path(search_root)
    matches = sorted(search_root.rglob(file_name))
    if not matches:
        raise FileNotFoundError(
            f"could not find '{file_name}' under {search_root}. "
            "Did you run scripts/00_download_data.py?"
        )
    if len(matches) > 1:
        print(f"Note: found {len(matches)} copies of {file_name}; using {matches[0]}")
    return matches[0]

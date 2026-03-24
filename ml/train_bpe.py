"""Train BPE merge tables for byte-pair encoding.

This script trains BPE merge tables on text corpora that can be used
for compression. The merge table is serialized for use in the Rust binary.

Usage:
    python train_bpe.py --corpus-dir ./corpora --output-file ./weights/bpe_merges.bin
"""

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def get_pairs(word: tuple[int, ...]) -> Counter:
    """Count all adjacent pairs in a word."""
    pairs = Counter()
    for i in range(len(word) - 1):
        pairs[(word[i], word[i + 1])] += 1
    return pairs


def merge_pair(word: tuple[int, ...], pair: tuple[int, int], new_token: int) -> tuple[int, ...]:
    """Merge all occurrences of a pair in a word."""
    result = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            result.append(new_token)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)


def train_bpe(data: bytes, num_merges: int = 256, min_freq: int = 3) -> list[tuple[int, int]]:
    """Train BPE merges on byte data.

    Args:
        data: Input byte sequence
        num_merges: Maximum number of merge operations
        min_freq: Minimum frequency for a pair to be merged

    Returns:
        List of (left, right) merge rules
    """
    words = [tuple(data)]

    merges: list[tuple[int, int]] = []
    next_token = 256

    for _ in range(num_merges):
        pair_counts: Counter = Counter()
        for word in words:
            pair_counts.update(get_pairs(word))

        pair_counts = Counter({k: v for k, v in pair_counts.items() if v >= min_freq})

        if not pair_counts:
            break

        best_pair = max(pair_counts, key=pair_counts.get)
        merges.append(best_pair)

        new_words = []
        for word in words:
            new_word = merge_pair(word, best_pair, next_token)
            new_words.append(new_word)
        words = new_words

        next_token += 1

    return merges


def train_bpe_with_corpus(
    corpus_files: list[Path],
    num_merges: int = 256,
    min_freq: int = 3,
) -> list[tuple[int, int]]:
    """Train BPE merges on multiple corpus files.

    Args:
        corpus_files: List of paths to corpus files
        num_merges: Maximum number of merge operations
        min_freq: Minimum frequency for a pair to be merged

    Returns:
        List of (left, right) merge rules
    """
    all_data = bytearray()
    for path in corpus_files:
        if path.exists():
            all_data.extend(path.read_bytes())

    return train_bpe(bytes(all_data), num_merges, min_freq)


def serialize_merges(merges: list[tuple[int, int]]) -> bytes:
    """Serialize merge rules to binary format.

    Format:
    - num_merges: u16 (little-endian)
    - For each merge:
        - left: u16 (little-endian)
        - right: u16 (little-endian)
    """
    data = bytearray()
    data.extend(len(merges).to_bytes(2, "little"))

    for left, right in merges:
        data.extend(left.to_bytes(2, "little"))
        data.extend(right.to_bytes(2, "little"))

    return bytes(data)


def deserialize_merges(data: bytes) -> list[tuple[int, int]]:
    """Deserialize merge rules from binary format."""
    if len(data) < 2:
        return []

    num_merges = int.from_bytes(data[:2], "little")
    merges = []

    offset = 2
    for _ in range(num_merges):
        if offset + 4 > len(data):
            break
        left = int.from_bytes(data[offset : offset + 2], "little")
        right = int.from_bytes(data[offset + 2 : offset + 4], "little")
        merges.append((left, right))
        offset += 4

    return merges


def default_merges() -> list[tuple[int, int]]:
    """Return default BPE merges for common English text patterns."""
    return [
        (ord("t"), ord("h")),
        (ord("h"), ord("e")),
        (ord("i"), ord("n")),
        (ord("e"), ord("r")),
        (ord("a"), ord("n")),
        (ord("r"), ord("e")),
        (ord("o"), ord("n")),
        (ord("e"), ord("s")),
        (ord("s"), ord("t")),
        (ord("e"), ord("n")),
        (ord("a"), ord("t")),
        (ord("e"), ord("d")),
        (ord("o"), ord("r")),
        (ord("n"), ord("d")),
        (ord("t"), ord("i")),
    ]


def train_and_save(
    corpus_files: list[Path],
    output_file: Path,
    num_merges: int = 256,
    min_freq: int = 3,
) -> None:
    """Train BPE merges and save to file."""
    print(f"Training BPE on {len(corpus_files)} files...")

    merges = train_bpe_with_corpus(corpus_files, num_merges, min_freq)

    print(f"Learned {len(merges)} merge rules")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    serialized = serialize_merges(merges)
    output_file.write_bytes(serialized)
    print(f"Saved merges to {output_file}")

    metadata = {
        "num_merges": len(merges),
        "format": "u16_count + [u16_left, u16_right] * num_merges",
        "source_files": [str(p) for p in corpus_files],
    }
    metadata_file = output_file.with_suffix(".json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {metadata_file}")


def apply_merges(data: bytes, merges: list[tuple[int, int]]) -> list[int]:
    """Apply learned BPE merges to data.

    Args:
        data: Input byte sequence
        merges: List of (left, right) merge rules

    Returns:
        Tokenized sequence
    """
    tokens = list(data)

    for i, (left, right) in enumerate(merges):
        new_token = 256 + i
        j = 0
        while j < len(tokens) - 1:
            if tokens[j] == left and tokens[j + 1] == right:
                tokens[j] = new_token
                del tokens[j + 1]
            else:
                j += 1

    return tokens


def compute_compression_ratio(data: bytes, merges: list[tuple[int, int]]) -> float:
    """Compute compression ratio after BPE tokenization.

    Returns ratio of original size to tokenized size.
    """
    tokens = apply_merges(data, merges)
    return len(data) / len(tokens) if tokens else 1.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train BPE merge tables")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Path to corpus directory",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("./weights/bpe_merges.bin"),
        help="Output file path",
    )
    parser.add_argument(
        "--num-merges",
        type=int,
        default=256,
        help="Maximum number of merge operations",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=3,
        help="Minimum frequency for a pair to be merged",
    )

    args = parser.parse_args()

    corpus_files = list(args.corpus_dir.glob("**/*"))
    corpus_files = [p for p in corpus_files if p.is_file() and not p.name.startswith(".")]

    if not corpus_files:
        print(f"No corpus files found in {args.corpus_dir}")
        print("Using default merges for common English patterns")
        merges = default_merges()
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        serialized = serialize_merges(merges)
        args.output_file.write_bytes(serialized)
        print(f"Saved {len(merges)} default merges to {args.output_file}")
    else:
        train_and_save(
            corpus_files,
            args.output_file,
            args.num_merges,
            args.min_freq,
        )

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm


def window_lengths_for_file(size: int) -> list[int]:
    if size < 8:
        return []
    return [8 * n for n in range(1, size // 8 + 1)]


def count_patterns(data: bytes | memoryview, length: int) -> Counter[bytes]:
    if length > len(data) or length < 1:
        return Counter()
    n = len(data) - length + 1
    mv = memoryview(data) if isinstance(data, bytes) else data
    counts: Counter[bytes] = Counter()
    for i in range(n):
        counts[bytes(mv[i : i + length])] += 1
    return counts


def analyze_length(data: bytes, length: int, top_k: int) -> dict:
    counts = count_patterns(data, length)
    total_windows = sum(counts.values())
    unique = len(counts)
    most_common = counts.most_common(top_k) if top_k > 0 else []
    return {
        "length": length,
        "windows": total_windows,
        "unique_patterns": unique,
        "top": [(p.hex(), c) for p, c in most_common],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load a file and, for each length L in 8, 16, …, 8·⌊|file|/8⌋, "
            "scan all L-byte sliding windows and summarize pattern frequencies."
        )
    )
    parser.add_argument("path", type=Path, help="Input file path")
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of most frequent patterns to show per length (0 = summary only)",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=min(32, (os.cpu_count() or 1) + 4),
        help="Thread pool size (useful under free-threaded CPython)",
    )
    args = parser.parse_args()

    path = args.path.resolve()
    if not path.is_file():
        print(f"error: not a file: {path}", file=sys.stderr)
        sys.exit(1)

    data = path.read_bytes()
    lengths = window_lengths_for_file(len(data))
    if not lengths:
        print(f"{path}: empty or shorter than 8 bytes; nothing to scan.")
        return

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = {
            ex.submit(analyze_length, data, L, args.top): L for L in lengths
        }
        for fut in tqdm(as_completed(futures), total=len(lengths), desc="Analyzing lengths"):
            results.append(fut.result())

    results.sort(key=lambda r: r["length"])
    for r in results:
        print(f"\nlength={r['length']} bytes  windows={r['windows']}  unique={r['unique_patterns']}")
        if args.top > 0 and r["top"]:
            for hex_pat, cnt in r["top"]:
                print(f"  {cnt:8d}  {hex_pat}")


if __name__ == "__main__":
    main()

"""Exploratory Data Analysis for NEXUS-COMPRESS Training Corpus.

This script performs comprehensive EDA on the Silesia-style corpus data,
analyzing file characteristics, byte distributions, entropy patterns, and
block type classifications using pure Polars DataFrames and matplotlib.

NO PANDAS - Polars only.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from ml.features import BlockType, extract_features

if TYPE_CHECKING:
    from collections.abc import Sequence


def scan_corpus_files(corpus_root: Path) -> list[Path]:
    """Scan all files in the corpus directory."""
    files = []
    for entry in corpus_root.rglob("*"):
        if entry.is_file() and not entry.name.startswith("."):
            files.append(entry)
    return sorted(files)


def analyze_file(filepath: Path, corpus_root: Path, peek_bytes: int = 65_536) -> dict | None:
    """Analyze a single file and return its characteristics."""
    try:
        with filepath.open("rb") as f:
            data = f.read(peek_bytes)

        if not data:
            return None

        file_size = filepath.stat().st_size
        features = extract_features(data)

        hist = np.zeros(256, dtype=np.int64)
        for b in data:
            hist[b] += 1

        non_zero_bytes = np.sum(hist[1:])
        ascii_bytes = sum(hist[b] for b in range(32, 127))
        control_bytes = sum(hist[b] for b in range(0, 32) if b not in (9, 10, 13))
        high_bytes = sum(hist[b] for b in range(128, 256))

        bigrams = Counter()
        for i in range(len(data) - 1):
            bigrams[(data[i], data[i + 1])] += 1
        most_common_bigram = bigrams.most_common(1)[0] if bigrams else ((0, 0), 0)
        bigram_diversity = len(bigrams) / max(len(data) - 1, 1)

        return {
            "filepath": str(filepath.relative_to(corpus_root.parent)),
            "filename": filepath.name,
            "parent_dir": filepath.parent.name,
            "extension": filepath.suffix or "(none)",
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "bytes_analyzed": len(data),
            "entropy": round(features["entropy"], 4),
            "entropy_normalized": round(features["entropy"] / 8.0, 4),
            "histogram_variance": round(features["histogram_variance"], 2),
            "run_density": round(features["run_density"], 4),
            "zero_density": round(features["zero_density"], 4),
            "bwt_benefit_estimate": round(features["bwt_benefit_estimate"], 4),
            "text_ratio": round(features["text_ratio"], 4),
            "repetition_ratio": round(features["repetition_ratio"], 4),
            "block_type": features["block_type"].name,
            "block_type_code": features["block_type"].value,
            "non_zero_ratio": round(non_zero_bytes / len(data), 4) if data else 0,
            "ascii_ratio": round(ascii_bytes / len(data), 4) if data else 0,
            "control_char_ratio": round(control_bytes / len(data), 4) if data else 0,
            "high_byte_ratio": round(high_bytes / len(data), 4) if data else 0,
            "unique_bytes": int(np.sum(hist > 0)),
            "byte_diversity": round(np.sum(hist > 0) / 256, 4),
            "most_common_byte": int(np.argmax(hist)),
            "most_common_byte_freq": int(hist.max()),
            "most_common_byte_ratio": round(hist.max() / len(data), 4) if data else 0,
            "bigram_diversity": round(bigram_diversity, 4),
            "most_common_bigram_count": most_common_bigram[1],
            "skewness": round(float(np.sum((hist - hist.mean()) ** 3) / (len(hist) * (hist.std() or 1) ** 3)), 4),
        }
    except (OSError, IOError):
        return None


def build_corpus_dataframe(corpus_root: Path, peek_bytes: int = 65_536) -> pl.DataFrame:
    """Build a Polars DataFrame with all corpus file analyses."""
    files = scan_corpus_files(corpus_root)

    print(f"Found {len(files)} files in corpus")
    print("Analyzing files...")

    records = []
    for i, filepath in enumerate(files, 1):
        if i % 100 == 0:
            print(f"  Processed {i}/{len(files)} files...")

        result = analyze_file(filepath, corpus_root, peek_bytes)
        if result:
            records.append(result)

    print(f"Successfully analyzed {len(records)} files")
    return pl.DataFrame(records)


def save_byte_distribution_plots(df: pl.DataFrame, output_dir: Path) -> None:
    """Create and save byte distribution analysis plots - pure Polars/matplotlib."""
    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    colors_husl = plt.cm.Set2(np.linspace(0, 1, 5))

    # 1. Entropy distribution by block type
    ax1 = fig.add_subplot(gs[0, 0])
    block_types = df["block_type"].unique().to_list()
    for idx, block_type in enumerate(block_types):
        subset = df.filter(pl.col("block_type") == block_type)["entropy"].to_numpy()
        ax1.hist(subset, bins=20, alpha=0.6, label=block_type, density=True, color=colors_husl[idx])
    ax1.set_xlabel("Entropy (bits)")
    ax1.set_ylabel("Density")
    ax1.set_title("Entropy Distribution by Block Type")
    ax1.legend()
    ax1.axvline(x=8.0, color="red", linestyle="--", alpha=0.5)

    # 2. File size distribution
    ax2 = fig.add_subplot(gs[0, 1])
    sizes = df["file_size_mb"].to_numpy()
    ax2.hist(sizes, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax2.set_xlabel("File Size (MB)")
    ax2.set_ylabel("Count")
    ax2.set_title("File Size Distribution")
    ax2.set_yscale("log")

    # 3. Block type counts
    ax3 = fig.add_subplot(gs[0, 2])
    block_counts = df.group_by("block_type").len().sort("len", descending=True)
    types_list = block_counts["block_type"].to_list()
    counts_list = block_counts["len"].to_list()
    colors = colors_husl[:len(types_list)]
    bars = ax3.barh(types_list, counts_list, color=colors)
    ax3.set_xlabel("Number of Files")
    ax3.set_title("Files by Block Type")
    for i, v in enumerate(counts_list):
        ax3.text(v + max(counts_list) * 0.01, i, str(v), va="center")

    # 4. Text ratio vs Entropy
    ax4 = fig.add_subplot(gs[1, 0])
    for idx, block_type in enumerate(block_types):
        subset = df.filter(pl.col("block_type") == block_type)
        text_ratios = subset["text_ratio"].to_numpy()
        entropies = subset["entropy"].to_numpy()
        sizes_scatter = np.clip(subset["file_size_mb"].to_numpy() * 3, 10, 150)
        ax4.scatter(text_ratios, entropies, c=[colors_husl[idx]], label=block_type, alpha=0.6, s=sizes_scatter)
    ax4.set_xlabel("Text Ratio")
    ax4.set_ylabel("Entropy (bits)")
    ax4.set_title("Text Ratio vs Entropy (size = file size)")
    ax4.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    # 5. Run density vs Zero density
    ax5 = fig.add_subplot(gs[1, 1])
    for idx, block_type in enumerate(block_types):
        subset = df.filter(pl.col("block_type") == block_type)
        run_densities = subset["run_density"].to_numpy()
        zero_densities = subset["zero_density"].to_numpy()
        ax5.scatter(run_densities, zero_densities, c=[colors_husl[idx]], label=block_type, alpha=0.6)
    ax5.set_xlabel("Run Density")
    ax5.set_ylabel("Zero Byte Density")
    ax5.set_title("Run Density vs Zero Density")
    ax5.legend()

    # 6. Byte diversity distribution (manual boxplot)
    ax6 = fig.add_subplot(gs[1, 2])
    diversity_data = []
    positions = []
    labels = []
    for idx, block_type in enumerate(block_types):
        values = df.filter(pl.col("block_type") == block_type)["byte_diversity"].to_numpy()
        diversity_data.append(values)
        positions.append(idx)
        labels.append(block_type)
    bp = ax6.boxplot(diversity_data, positions=positions, tick_labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors_husl[:len(block_types)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax6.set_xlabel("Block Type")
    ax6.set_ylabel("Byte Diversity (unique/256)")
    ax6.set_title("Byte Diversity by Block Type")
    plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 7. BWT Benefit Estimate
    ax7 = fig.add_subplot(gs[2, 0])
    for idx, block_type in enumerate(block_types):
        subset = df.filter(pl.col("block_type") == block_type)["bwt_benefit_estimate"].to_numpy()
        ax7.hist(subset, bins=20, alpha=0.6, label=block_type, density=True, color=colors_husl[idx])
    ax7.set_xlabel("BWT Benefit Estimate")
    ax7.set_ylabel("Density")
    ax7.set_title("BWT Benefit Estimate by Block Type")
    ax7.legend()

    # 8. Repetition ratio
    ax8 = fig.add_subplot(gs[2, 1])
    rep_data = df.group_by("block_type").agg(pl.col("repetition_ratio").mean().alias("mean_rep")).sort("block_type")
    types_rep = rep_data["block_type"].to_list()
    means_rep = rep_data["mean_rep"].to_list()
    colors_rep = colors_husl[:len(types_rep)]
    ax8.bar(types_rep, means_rep, color=colors_rep)
    ax8.set_xlabel("Block Type")
    ax8.set_ylabel("Mean Repetition Ratio")
    ax8.set_title("Average Repetition Ratio by Block Type")
    plt.setp(ax8.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 9. File size vs Entropy
    ax9 = fig.add_subplot(gs[2, 2])
    for idx, block_type in enumerate(block_types):
        subset = df.filter(pl.col("block_type") == block_type)
        sizes_scatter = subset["file_size_mb"].to_numpy()
        entropies_scatter = subset["entropy"].to_numpy()
        ax9.scatter(sizes_scatter, entropies_scatter, c=[colors_husl[idx]], label=block_type, alpha=0.6)
    ax9.set_xlabel("File Size (MB)")
    ax9.set_ylabel("Entropy (bits)")
    ax9.set_title("File Size vs Entropy")
    ax9.set_xscale("log")
    ax9.legend()

    plt.suptitle("NEXUS-COMPRESS Training Corpus - Byte Distribution Analysis", fontsize=14, y=1.02)
    plt.savefig(output_dir / "byte_distribution_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_correlation_analysis(df: pl.DataFrame, output_dir: Path) -> None:
    """Create correlation heatmaps using pure numpy/polars - NO PANDAS."""
    numeric_cols = [
        "entropy", "entropy_normalized", "histogram_variance", "run_density",
        "zero_density", "bwt_benefit_estimate", "text_ratio", "repetition_ratio",
        "non_zero_ratio", "ascii_ratio", "control_char_ratio", "high_byte_ratio",
        "unique_bytes", "byte_diversity", "most_common_byte_ratio", "bigram_diversity",
    ]

    data_matrix = df.select(numeric_cols).to_numpy()
    corr_matrix = np.corrcoef(data_matrix.T)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    # Full correlation heatmap
    ax1 = axes[0]
    im1 = ax1.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax1.set_xticks(range(len(numeric_cols)))
    ax1.set_yticks(range(len(numeric_cols)))
    ax1.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
    ax1.set_yticklabels(numeric_cols, fontsize=8)
    ax1.set_title("Feature Correlation Matrix")

    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            text = ax1.text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center", fontsize=6)

    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Strong correlations only (|r| > 0.5)
    ax2 = axes[1]
    strong_corr = corr_matrix.copy()
    strong_corr[(np.abs(strong_corr) < 0.5) | (np.eye(len(numeric_cols), dtype=bool))] = np.nan

    im2 = ax2.imshow(strong_corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(numeric_cols)))
    ax2.set_yticks(range(len(numeric_cols)))
    ax2.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
    ax2.set_yticklabels(numeric_cols, fontsize=8)
    ax2.set_title("Strong Correlations Only (|r| >= 0.5)")

    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            if not np.isnan(strong_corr[i, j]):
                ax2.text(j, i, f"{strong_corr[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white")

    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_dir / "correlation_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_block_type_analysis(df: pl.DataFrame, output_dir: Path) -> pl.DataFrame:
    """Create detailed block type analysis plots - pure Polars."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    summary = df.group_by("block_type").agg([
        pl.len().alias("count"),
        pl.col("file_size_mb").sum().alias("total_size_mb"),
        pl.col("file_size_mb").mean().alias("mean_size_mb"),
        pl.col("entropy").mean().alias("mean_entropy"),
        pl.col("text_ratio").mean().alias("mean_text_ratio"),
        pl.col("run_density").mean().alias("mean_run_density"),
        pl.col("byte_diversity").mean().alias("mean_diversity"),
    ]).sort("count", descending=True)

    colors_husl = plt.cm.Set2(np.linspace(0, 1, 5))

    # Plot 1: Mean entropy by block type
    ax1 = axes[0, 0]
    types_list = summary["block_type"].to_list()
    entropy_list = summary["mean_entropy"].to_list()
    ax1.bar(types_list, entropy_list, color=colors_husl[:len(types_list)])
    ax1.set_ylabel("Mean Entropy (bits)")
    ax1.set_title("Mean Entropy by Block Type")
    ax1.set_ylim(0, 8)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Plot 2: Mean text ratio by block type
    ax2 = axes[0, 1]
    text_list = summary["mean_text_ratio"].to_list()
    ax2.bar(types_list, text_list, color=colors_husl[:len(types_list)])
    ax2.set_ylabel("Mean Text Ratio")
    ax2.set_title("Mean Text Ratio by Block Type")
    ax2.set_ylim(0, 1)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Plot 3: File count by block type
    ax3 = axes[0, 2]
    count_list = summary["count"].to_list()
    colors_pie = colors_husl[:len(types_list)]
    ax3.pie(count_list, labels=types_list, autopct="%1.1f%%", colors=colors_pie)
    ax3.set_title("File Distribution by Block Type")

    # Plot 4: Mean run density
    ax4 = axes[1, 0]
    run_list = summary["mean_run_density"].to_list()
    ax4.bar(types_list, run_list, color=colors_husl[:len(types_list)])
    ax4.set_ylabel("Mean Run Density")
    ax4.set_title("Mean Run Density by Block Type")
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Plot 5: Mean file size
    ax5 = axes[1, 1]
    size_list = summary["mean_size_mb"].to_list()
    ax5.bar(types_list, size_list, color=colors_husl[:len(types_list)])
    ax5.set_ylabel("Mean Size (MB)")
    ax5.set_title("Mean File Size by Block Type")
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Plot 6: Mean byte diversity
    ax6 = axes[1, 2]
    div_list = summary["mean_diversity"].to_list()
    ax6.bar(types_list, div_list, color=colors_husl[:len(types_list)])
    ax6.set_ylabel("Mean Byte Diversity")
    ax6.set_title("Mean Byte Diversity by Block Type")
    plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.suptitle("Block Type Analysis Summary", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "block_type_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    return summary


def save_directory_analysis(df: pl.DataFrame, output_dir: Path) -> pl.DataFrame:
    """Analyze patterns by parent directory - pure Polars."""
    dir_summary = df.group_by("parent_dir").agg([
        pl.len().alias("file_count"),
        pl.col("file_size_mb").sum().alias("total_size_mb"),
        pl.col("file_size_mb").mean().alias("mean_size_mb"),
        pl.col("entropy").mean().alias("mean_entropy"),
        pl.col("text_ratio").mean().alias("mean_text_ratio"),
    ]).sort("total_size_mb", descending=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Top 10 directories by size
    ax1 = axes[0, 0]
    top_dirs = dir_summary.head(10)
    dirs_list = top_dirs["parent_dir"].to_list()
    sizes_list = top_dirs["total_size_mb"].to_list()
    ax1.barh(dirs_list, sizes_list, color="steelblue")
    ax1.set_xlabel("Total Size (MB)")
    ax1.set_title("Top 10 Directories by Total Size")
    ax1.invert_yaxis()

    # File count per directory
    ax2 = axes[0, 1]
    counts_list = top_dirs["file_count"].to_list()
    ax2.barh(dirs_list, counts_list, color="coral")
    ax2.set_xlabel("File Count")
    ax2.set_title("File Count (Top 10 by Size)")
    ax2.invert_yaxis()

    # Mean entropy by directory
    ax3 = axes[1, 0]
    entropy_dirs = dir_summary.sort("mean_entropy", descending=True).head(10)
    dirs_ent = entropy_dirs["parent_dir"].to_list()
    ents_list = entropy_dirs["mean_entropy"].to_list()
    ax3.barh(dirs_ent, ents_list, color="forestgreen")
    ax3.set_xlabel("Mean Entropy (bits)")
    ax3.set_title("Top 10 Directories by Mean Entropy")
    ax3.invert_yaxis()

    # Mean text ratio by directory
    ax4 = axes[1, 1]
    text_dirs = dir_summary.sort("mean_text_ratio", descending=True).head(10)
    dirs_text = text_dirs["parent_dir"].to_list()
    texts_list = text_dirs["mean_text_ratio"].to_list()
    ax4.barh(dirs_text, texts_list, color="mediumpurple")
    ax4.set_xlabel("Mean Text Ratio")
    ax4.set_title("Top 10 Directories by Text Ratio")
    ax4.invert_yaxis()

    plt.suptitle("Directory-Level Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "directory_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    return dir_summary


def save_extension_analysis(df: pl.DataFrame, output_dir: Path) -> pl.DataFrame:
    """Analyze patterns by file extension - pure Polars."""
    ext_summary = df.group_by("extension").agg([
        pl.len().alias("file_count"),
        pl.col("file_size_mb").sum().alias("total_size_mb"),
        pl.col("entropy").mean().alias("mean_entropy"),
        pl.col("text_ratio").mean().alias("mean_text_ratio"),
    ]).sort("file_count", descending=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Top extensions by file count
    ax1 = axes[0, 0]
    top_ext = ext_summary.head(15)
    exts_list = top_ext["extension"].to_list()
    counts_list = top_ext["file_count"].to_list()
    ax1.barh(exts_list, counts_list, color="steelblue")
    ax1.set_xlabel("File Count")
    ax1.set_title("Top 15 File Extensions by Count")
    ax1.invert_yaxis()

    # Extensions by total size
    ax2 = axes[0, 1]
    size_ext = ext_summary.sort("total_size_mb", descending=True).head(15)
    exts_size = size_ext["extension"].to_list()
    sizes_list = size_ext["total_size_mb"].to_list()
    ax2.barh(exts_size, sizes_list, color="coral")
    ax2.set_xlabel("Total Size (MB)")
    ax2.set_title("Top 15 Extensions by Total Size")
    ax2.invert_yaxis()

    # Mean entropy by extension (min 5 files)
    ax3 = axes[1, 0]
    entropy_ext = ext_summary.filter(pl.col("file_count") >= 5).sort("mean_entropy", descending=True).head(15)
    if len(entropy_ext) > 0:
        exts_ent = entropy_ext["extension"].to_list()
        ents_list = entropy_ext["mean_entropy"].to_list()
        ax3.barh(exts_ent, ents_list, color="forestgreen")
        ax3.set_xlabel("Mean Entropy (bits)")
        ax3.set_title("Mean Entropy by Extension (min 5 files)")
        ax3.invert_yaxis()

    # Mean text ratio by extension
    ax4 = axes[1, 1]
    text_ext = ext_summary.filter(pl.col("file_count") >= 5).sort("mean_text_ratio", descending=True).head(15)
    if len(text_ext) > 0:
        exts_text = text_ext["extension"].to_list()
        texts_list = text_ext["mean_text_ratio"].to_list()
        ax4.barh(exts_text, texts_list, color="mediumpurple")
        ax4.set_xlabel("Mean Text Ratio")
        ax4.set_title("Mean Text Ratio by Extension (min 5 files)")
        ax4.invert_yaxis()

    plt.suptitle("File Extension Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "extension_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    return ext_summary


def generate_sample_byte_histograms(df: pl.DataFrame, corpus_root: Path, output_dir: Path) -> None:
    """Generate byte histograms for sample files of each block type."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    block_types = [bt.name for bt in BlockType]

    for idx, block_type in enumerate(block_types):
        if idx >= len(axes):
            break

        sample_file = df.filter(pl.col("block_type") == block_type)
        if len(sample_file) == 0:
            continue

        sample_rows = sample_file.sample(min(1, len(sample_file)), seed=42 + idx)
        filepath = corpus_root.parent / sample_rows["filepath"][0]

        try:
            with filepath.open("rb") as f:
                data = f.read(65_536)

            hist = np.zeros(256, dtype=np.int64)
            for b in data:
                hist[b] += 1

            ax = axes[idx]
            bars = ax.bar(range(256), hist, width=1.0, alpha=0.7)

            for i, bar in enumerate(bars):
                if 32 <= i < 127:
                    bar.set_color("green")
                elif i == 0:
                    bar.set_color("red")
                elif i in (9, 10, 13):
                    bar.set_color("blue")
                elif i < 32:
                    bar.set_color("orange")
                else:
                    bar.set_color("purple")

            ax.set_xlabel("Byte Value")
            ax.set_ylabel("Frequency")
            ax.set_title(f"{block_type}: {filepath.name}")
            ax.set_xlim(0, 256)

        except (OSError, IndexError):
            ax.text(0.5, 0.5, f"No sample for {block_type}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(block_type)

    if len(block_types) < len(axes):
        ax = axes[-1]
        ax.axis("off")
        legend_elements = [
            Patch(facecolor="green", label="Printable ASCII (32-126)"),
            Patch(facecolor="red", label="Null (0)"),
            Patch(facecolor="blue", label="Whitespace (9,10,13)"),
            Patch(facecolor="orange", label="Control (1-31)"),
            Patch(facecolor="purple", label="High bytes (128-255)"),
        ]
        ax.legend(handles=legend_elements, loc="center")

    plt.suptitle("Sample Byte Histograms by Block Type", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "sample_byte_histograms.png", dpi=150, bbox_inches="tight")
    plt.close()


def generate_statistics_report(df: pl.DataFrame, output_dir: Path) -> None:
    """Generate comprehensive statistics report as JSON and text - pure Polars."""
    report = {}

    # Overall statistics
    report["overall"] = {
        "total_files": len(df),
        "total_size_mb": round(df["file_size_mb"].sum(), 2),
        "mean_file_size_mb": round(df["file_size_mb"].mean(), 2),
        "median_file_size_mb": round(df["file_size_mb"].median(), 2),
        "mean_entropy": round(df["entropy"].mean(), 4),
        "median_entropy": round(df["entropy"].median(), 4),
        "mean_text_ratio": round(df["text_ratio"].mean(), 4),
        "mean_run_density": round(df["run_density"].mean(), 4),
    }

    # Block type statistics
    block_stats = df.group_by("block_type").agg([
        pl.len().alias("count"),
        pl.col("file_size_mb").sum().alias("total_size_mb"),
        pl.col("file_size_mb").mean().alias("mean_size_mb"),
        pl.col("entropy").mean().alias("mean_entropy"),
        pl.col("entropy").std().alias("std_entropy"),
        pl.col("text_ratio").mean().alias("mean_text_ratio"),
        pl.col("run_density").mean().alias("mean_run_density"),
        pl.col("bwt_benefit_estimate").mean().alias("mean_bwt_benefit"),
    ]).sort("count", descending=True)
    report["by_block_type"] = block_stats.to_dicts()

    # Extension statistics
    ext_stats = df.group_by("extension").agg([
        pl.len().alias("count"),
        pl.col("entropy").mean().alias("mean_entropy"),
    ]).sort("count", descending=True).head(10)
    report["top_extensions"] = ext_stats.to_dicts()

    # Size quantiles using numpy
    size_arr = df["file_size_mb"].to_numpy()
    report["size_quartiles_mb"] = {
        "q25": round(float(np.percentile(size_arr, 25)), 2),
        "q50": round(float(np.percentile(size_arr, 50)), 2),
        "q75": round(float(np.percentile(size_arr, 75)), 2),
        "q90": round(float(np.percentile(size_arr, 90)), 2),
        "q95": round(float(np.percentile(size_arr, 95)), 2),
        "q99": round(float(np.percentile(size_arr, 99)), 2),
    }

    # Entropy quantiles
    entropy_arr = df["entropy"].to_numpy()
    report["entropy_quartiles"] = {
        "q25": round(float(np.percentile(entropy_arr, 25)), 4),
        "q50": round(float(np.percentile(entropy_arr, 50)), 4),
        "q75": round(float(np.percentile(entropy_arr, 75)), 4),
        "q90": round(float(np.percentile(entropy_arr, 90)), 4),
        "q95": round(float(np.percentile(entropy_arr, 95)), 4),
        "q99": round(float(np.percentile(entropy_arr, 99)), 4),
    }

    # High entropy files
    high_entropy = df.filter(pl.col("entropy") > 7.5).select(["filepath", "entropy", "block_type"]).to_dicts()
    report["high_entropy_files"] = high_entropy

    # Low entropy files
    low_entropy = df.filter(pl.col("entropy") < 2.0).select(["filepath", "entropy", "block_type"]).to_dicts()
    report["low_entropy_files"] = low_entropy

    # Large files
    large_files = df.filter(pl.col("file_size_mb") > 10).select(["filepath", "file_size_mb", "block_type"]).to_dicts()
    report["large_files"] = large_files

    # Save JSON
    with open(output_dir / "statistics_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Save text report
    with open(output_dir / "statistics_report.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("NEXUS-COMPRESS Training Corpus - Statistics Report\n")
        f.write("=" * 70 + "\n\n")

        f.write("OVERALL STATISTICS\n")
        f.write("-" * 40 + "\n")
        for key, value in report["overall"].items():
            f.write(f"  {key}: {value}\n")

        f.write("\nBLOCK TYPE DISTRIBUTION\n")
        f.write("-" * 40 + "\n")
        for row in report["by_block_type"]:
            f.write(f"  {row['block_type']}: {row['count']} files ({row['total_size_mb']:.1f} MB total)\n")
            f.write(f"    Mean entropy: {row['mean_entropy']:.4f}, Text ratio: {row['mean_text_ratio']:.4f}\n")

        f.write("\nSIZE QUARTILES (MB)\n")
        f.write("-" * 40 + "\n")
        for key, value in report["size_quartiles_mb"].items():
            f.write(f"  {key}: {value}\n")

        f.write("\nENTROPY QUARTILES\n")
        f.write("-" * 40 + "\n")
        for key, value in report["entropy_quartiles"].items():
            f.write(f"  {key}: {value}\n")

        f.write("\nHIGH ENTROPY FILES (> 7.5 bits)\n")
        f.write("-" * 40 + "\n")
        for file_info in report["high_entropy_files"][:10]:
            f.write(f"  {file_info['filepath']}: {file_info['entropy']:.4f} ({file_info['block_type']})\n")

        f.write("\nLOW ENTROPY FILES (< 2.0 bits)\n")
        f.write("-" * 40 + "\n")
        for file_info in report["low_entropy_files"][:10]:
            f.write(f"  {file_info['filepath']}: {file_info['entropy']:.4f} ({file_info['block_type']})\n")

        f.write("\n" + "=" * 70 + "\n")


def save_parquet(df: pl.DataFrame, output_dir: Path) -> None:
    """Save the DataFrame to Parquet format for efficient storage."""
    parquet_path = output_dir / "corpus_analysis.parquet"
    df.write_parquet(parquet_path, compression="zstd")
    print(f"Saved DataFrame to {parquet_path}")


def save_csv(df: pl.DataFrame, output_dir: Path) -> None:
    """Save the DataFrame to CSV format for easy viewing."""
    csv_path = output_dir / "corpus_analysis.csv"
    df.write_csv(csv_path)
    print(f"Saved DataFrame to {csv_path}")


def run_eda(corpus_root: Path | str | None = None, output_dir: Path | str | None = None) -> pl.DataFrame:
    """Run full exploratory data analysis on the training corpus.

    Args:
        corpus_root: Path to the training corpus directory. Defaults to project_root/train-data.
        output_dir: Directory to save analysis outputs. Defaults to project_root/eda_output.

    Returns:
        Polars DataFrame with all analysis data.
    """
    if corpus_root is None:
        corpus_root = Path(__file__).parent.parent / "train-data"
    else:
        corpus_root = Path(corpus_root)

    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "eda_output"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NEXUS-COMPRESS Training Corpus - Exploratory Data Analysis")
    print("=" * 70)
    print(f"\nCorpus root: {corpus_root.resolve()}")
    print(f"Output directory: {output_dir.resolve()}")

    print("\n" + "-" * 40)
    print("STEP 1: Building corpus DataFrame...")
    df = build_corpus_dataframe(corpus_root)

    print("\n" + "-" * 40)
    print("STEP 2: Saving data files...")
    save_parquet(df, output_dir)
    save_csv(df, output_dir)

    print("\n" + "-" * 40)
    print("STEP 3: Generating distribution plots...")
    save_byte_distribution_plots(df, output_dir)
    print(f"  Saved: byte_distribution_analysis.png")

    print("\nSTEP 4: Generating correlation analysis...")
    save_correlation_analysis(df, output_dir)
    print(f"  Saved: correlation_analysis.png")

    print("\nSTEP 5: Generating block type analysis...")
    summary = save_block_type_analysis(df, output_dir)
    print(f"  Saved: block_type_analysis.png")

    print("\nSTEP 6: Generating directory analysis...")
    dir_summary = save_directory_analysis(df, output_dir)
    print(f"  Saved: directory_analysis.png")

    print("\nSTEP 7: Generating extension analysis...")
    ext_summary = save_extension_analysis(df, output_dir)
    print(f"  Saved: extension_analysis.png")

    print("\nSTEP 8: Generating sample histograms...")
    generate_sample_byte_histograms(df, corpus_root, output_dir)
    print(f"  Saved: sample_byte_histograms.png")

    print("\nSTEP 9: Generating statistics report...")
    generate_statistics_report(df, output_dir)
    print(f"  Saved: statistics_report.json")
    print(f"  Saved: statistics_report.txt")

    print("\n" + "=" * 70)
    print("EDA SUMMARY")
    print("=" * 70)
    print(f"Total files analyzed: {len(df)}")
    print(f"Total size: {df['file_size_mb'].sum():.2f} MB")
    print(f"Mean file size: {df['file_size_mb'].mean():.2f} MB")
    print(f"Mean entropy: {df['entropy'].mean():.4f} bits")
    print("\nBlock type distribution:")
    for row in summary.to_dicts():
        pct = row["count"] / len(df) * 100
        print(f"  {row['block_type']:12s}: {row['count']:4d} files ({pct:5.1f}%) - "
              f"entropy: {row['mean_entropy']:.2f} bits")

    print("\n" + "=" * 70)
    print(f"All outputs saved to: {output_dir.resolve()}")
    print("=" * 70)

    return df


if __name__ == "__main__":
    import sys

    corpus_arg = sys.argv[1] if len(sys.argv) > 1 else None
    output_arg = sys.argv[2] if len(sys.argv) > 2 else None

    run_eda(corpus_arg, output_arg)

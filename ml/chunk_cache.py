"""Disk-based caching for preprocessed training chunks.

This module provides persistent caching of:
1. Raw data chunks extracted from corpus files
2. Feature vectors extracted from chunks
3. Empirical labels computed by testing transform combinations

The cache is indexed by a hash of corpus configuration and chunk parameters,
ensuring cache invalidation when inputs change.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class ChunkCacheEntry(TypedDict):
    """Single cached chunk with its precomputed data."""

    chunk_data: bytes
    feature_vec: NDArray[np.float32]
    label_vec: NDArray[np.float32]
    group_id: int
    source_file: str
    chunk_index: int


class CacheMetadata(TypedDict):
    """Cache metadata for validation."""

    version: int
    created_at: float
    corpus_hash: str
    num_chunks: int
    block_size: int
    use_empirical: bool
    corpus_dir: str
    domain: str


CACHE_VERSION = 5


def compute_corpus_hash(
    corpus_dir: Path,
    block_size: int,
    use_empirical: bool,
    skip_suffixes: frozenset[str],
    domain: str = "text",
) -> str:
    """Compute a hash representing the corpus configuration.

    This hash is used to invalidate the cache when the corpus changes.
    The domain parameter ensures text and image caches never share a key,
    and that chain-recipe changes (which are domain-specific) invalidate
    the corresponding cache.
    """
    hasher = hashlib.sha256()
    hasher.update(str(corpus_dir.resolve()).encode())
    hasher.update(str(block_size).encode())
    hasher.update(str(use_empirical).encode())
    hasher.update(str(sorted(skip_suffixes)).encode())
    hasher.update(domain.encode())

    # Include file mtimes and sizes for actual files
    if corpus_dir.exists():
        files = sorted(corpus_dir.rglob("*"))
        for f in files[:1000]:  # Limit to avoid huge hashes
            if f.is_file() and not f.name.startswith("."):
                try:
                    stat = f.stat()
                    hasher.update(f.name.encode())
                    hasher.update(str(stat.st_mtime).encode())
                    hasher.update(str(stat.st_size).encode())
                except OSError:
                    continue

    return hasher.hexdigest()[:16]


def get_cache_path(
    cache_dir: Path,
    corpus_dir: Path,
    block_size: int,
    use_empirical: bool,
    skip_suffixes: frozenset[str],
    domain: str = "text",
) -> Path:
    """Get the cache file path for a given configuration."""
    corpus_hash = compute_corpus_hash(corpus_dir, block_size, use_empirical, skip_suffixes, domain)
    cache_filename = f"chunks_{domain}_{corpus_hash}_{block_size}_{use_empirical}.pkl"
    return cache_dir / cache_filename


class ChunkCache:
    """Persistent cache for preprocessed training chunks.

    This cache stores:
    - Raw chunk data (bytes)
    - Precomputed feature vectors (32-dim)
    - Precomputed empirical labels (multi-hot transform actions)

    The cache is saved to disk after the first epoch and reused for
    subsequent epochs, dramatically speeding up training.
    """

    def __init__(
        self,
        cache_dir: Path = Path("./cache"),
        max_memory_chunks: int = 100_000,
    ):
        self.cache_dir = cache_dir
        self.max_memory_chunks = max_memory_chunks
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._chunks: list[bytes] = []
        self._features: NDArray[np.float32] | None = None
        self._labels: NDArray[np.float32] | None = None
        self._groups: NDArray[np.int32] | None = None
        self._group_names: list[str] = []
        self._metadata: CacheMetadata | None = None
        self._cache_path: Path | None = None

    def compute_cache_key(
        self,
        corpus_dir: Path,
        block_size: int,
        use_empirical: bool,
        skip_suffixes: frozenset[str],
        domain: str = "text",
    ) -> Path:
        """Compute the cache file path for this configuration."""
        return get_cache_path(
            self.cache_dir, corpus_dir, block_size, use_empirical, skip_suffixes, domain
        )

    def exists(
        self,
        corpus_dir: Path,
        block_size: int,
        use_empirical: bool,
        skip_suffixes: frozenset[str],
        domain: str = "text",
    ) -> bool:
        """Check if a valid cache exists for this configuration."""
        cache_path = self.compute_cache_key(
            corpus_dir, block_size, use_empirical, skip_suffixes, domain
        )
        return cache_path.exists()

    def load(
        self,
        corpus_dir: Path,
        block_size: int,
        use_empirical: bool,
        skip_suffixes: frozenset[str],
        domain: str = "text",
    ) -> bool:
        """Load cached chunks from disk.

        Returns True if cache was loaded successfully, False otherwise.
        """
        cache_path = self.compute_cache_key(
            corpus_dir, block_size, use_empirical, skip_suffixes, domain
        )
        self._cache_path = cache_path

        if not cache_path.exists():
            return False

        try:
            with open(cache_path, "rb") as f:
                data = pickle.load(f)

            self._metadata = data["metadata"]
            self._chunks = data["chunks"]
            self._features = data["features"]
            self._labels = data["labels"]
            self._groups = data.get("groups")
            self._group_names = data.get("group_names", [])

            # Validate metadata
            expected_hash = compute_corpus_hash(
                corpus_dir, block_size, use_empirical, skip_suffixes, domain
            )
            if self._metadata["corpus_hash"] != expected_hash:
                print("Cache hash mismatch, regenerating...")
                return False

            if self._metadata["version"] != CACHE_VERSION:
                print("Cache version mismatch, regenerating...")
                return False

            if self._metadata.get("domain", "text") != domain:
                print("Cache domain mismatch, regenerating...")
                return False

            return True
        except Exception as e:
            print(f"Cache load failed: {e}, regenerating...")
            return False

    def save(self) -> None:
        """Save cached chunks to disk."""
        if self._metadata is None or self._cache_path is None:
            raise RuntimeError("Cannot save: cache not initialized")

        data = {
            "metadata": self._metadata,
            "chunks": self._chunks,
            "features": self._features,
            "labels": self._labels,
            "groups": self._groups,
            "group_names": self._group_names,
        }

        # Use a temp file and atomic rename to avoid corruption
        temp_path = self._cache_path.with_suffix(".tmp")
        with open(temp_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.rename(self._cache_path)

    def initialize(
        self,
        corpus_dir: Path,
        block_size: int,
        use_empirical: bool,
        skip_suffixes: frozenset[str],
        chunks: list[bytes],
        features: NDArray[np.float32],
        labels: NDArray[np.float32],
        groups: NDArray[np.int32] | None = None,
        group_names: list[str] | None = None,
        domain: str = "text",
    ) -> None:
        """Initialize cache with computed data and save to disk."""
        corpus_hash = compute_corpus_hash(
            corpus_dir, block_size, use_empirical, skip_suffixes, domain
        )
        self._metadata = {
            "version": CACHE_VERSION,
            "created_at": time.time(),
            "corpus_hash": corpus_hash,
            "num_chunks": len(chunks),
            "block_size": block_size,
            "use_empirical": use_empirical,
            "corpus_dir": str(corpus_dir),
            "domain": domain,
        }
        self._chunks = chunks
        self._features = features
        self._labels = labels
        self._groups = groups
        self._group_names = [] if group_names is None else list(group_names)
        self._cache_path = self.compute_cache_key(
            corpus_dir, block_size, use_empirical, skip_suffixes, domain
        )

        self.save()

    def get_data(
        self,
    ) -> tuple[list[bytes], NDArray[np.float32], NDArray[np.float32], NDArray[np.int32] | None]:
        """Get cached data as (chunks, features, labels, groups)."""
        if self._features is None or self._labels is None:
            raise RuntimeError("Cache not loaded or initialized")
        return self._chunks, self._features, self._labels, self._groups

    def clear(self) -> None:
        """Clear in-memory cache."""
        self._chunks = []
        self._features = None
        self._labels = None
        self._groups = None
        self._group_names = []
        self._metadata = None

    def get_cache_info(self) -> dict:
        """Get information about the current cache."""
        if self._metadata is None:
            return {"status": "not_loaded"}

        return {
            "status": "loaded",
            "version": self._metadata["version"],
            "created_at": self._metadata["created_at"],
            "num_chunks": self._metadata["num_chunks"],
            "block_size": self._metadata["block_size"],
            "use_empirical": self._metadata["use_empirical"],
            "corpus_hash": self._metadata["corpus_hash"],
            "domain": self._metadata.get("domain", "text"),
        }


def build_cached_dataset(
    chunks: list[bytes],
    use_empirical: bool,
    num_workers: int,
    parallel_mode: str,
    desc: str = "Building dataset",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build dataset with progress bar and optional caching.

    This is a thin wrapper around _parallel_map_policy_rows that adds progress.
    """
    from ml.train_learned_reorder import _parallel_map_policy_rows

    # Process with progress bar
    feats, labs = _parallel_map_policy_rows(chunks, use_empirical, num_workers, parallel_mode)

    return feats, labs

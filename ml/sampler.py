"""Per-epoch corpus sampling with minimum coverage per document type.

Documents are classified with :func:`ml.features.extract_features` on a prefix
of bytes, using ``block_type`` as the type label. Each training epoch can draw
a fresh random subset while guaranteeing at least ``min_per_type`` paths for
every :class:`ml.features.BlockType` that appears in the corpus with enough
examples.

Corpora such as Silesia use many extensionless files (e.g. ``dickens``, ``nci``).
Suffix-based filtering is optional: paths with no ``Path.suffix`` are never
dropped because of suffix rules; pass :data:`SKIP_TRAINING_ARTIFACT_SUFFIXES`
only when you want to exclude known non-corpus artifacts.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ml.features import BlockType, extract_features

_DEFAULT_SKIP_SUFFIXES: frozenset[str] = frozenset()

SKIP_TRAINING_ARTIFACT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".bin",
        ".pt",
        ".pth",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".npz",
        ".json",
    }
)


class DocumentScope(Enum):
    TOP_LEVEL = "top_level"
    ALL_FILES = "all_files"


@dataclass(frozen=True)
class GroupedDocumentPath:
    group: str
    path: Path


def corpus_file_is_candidate(path: Path, skip_suffixes: frozenset[str]) -> bool:
    if not path.is_file() or path.name.startswith("."):
        return False
    if not skip_suffixes:
        return True
    suf = path.suffix.lower()
    if not suf:
        return True
    return suf not in skip_suffixes


def _should_skip_file(path: Path, skip_suffixes: frozenset[str]) -> bool:
    return not corpus_file_is_candidate(path, skip_suffixes)


def read_document_peek(
    path: Path,
    max_bytes: int,
    skip_suffixes: frozenset[str] = _DEFAULT_SKIP_SUFFIXES,
) -> bytes:
    if path.is_file():
        if _should_skip_file(path, skip_suffixes):
            return b""
        try:
            with path.open("rb") as f:
                return f.read(max_bytes)
        except OSError:
            return b""

    if path.is_dir():
        buf = bytearray()
        try:
            for child in sorted(path.rglob("*")):
                if not child.is_file() or _should_skip_file(child, skip_suffixes):
                    continue
                try:
                    with child.open("rb") as f:
                        while len(buf) < max_bytes:
                            piece = f.read(max_bytes - len(buf))
                            if not piece:
                                break
                            buf.extend(piece)
                except OSError:
                    continue
                if len(buf) >= max_bytes:
                    break
        except OSError:
            return b""
        return bytes(buf)

    return b""


def discover_document_paths(
    corpus_root: Path,
    scope: DocumentScope = DocumentScope.TOP_LEVEL,
    skip_suffixes: frozenset[str] = _DEFAULT_SKIP_SUFFIXES,
) -> list[Path]:
    root = corpus_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(corpus_root)

    if scope is DocumentScope.TOP_LEVEL:
        entries = sorted(p for p in root.iterdir() if p.is_file() or p.is_dir())
        return [p for p in entries if read_document_peek(p, 1, skip_suffixes)]

    paths: list[Path] = []
    for p in sorted(root.rglob("*")):
        if _should_skip_file(p, skip_suffixes):
            continue
        paths.append(p)
    return paths


def classify_document_path(
    path: Path,
    peek_bytes: int = 65_536,
    skip_suffixes: frozenset[str] = _DEFAULT_SKIP_SUFFIXES,
) -> BlockType:
    data = read_document_peek(path, peek_bytes, skip_suffixes)
    return extract_features(data)["block_type"]


@dataclass
class CorpusEpochSampler:
    corpus_root: Path
    min_per_type: int = 2
    sample_size: int | None = None
    seed: int | None = None
    peek_bytes: int = 65_536
    scope: DocumentScope = DocumentScope.TOP_LEVEL
    skip_suffixes: frozenset[str] = field(default_factory=lambda: _DEFAULT_SKIP_SUFFIXES)
    _paths: list[Path] = field(default_factory=list, repr=False, init=False)
    _by_type: dict[BlockType, list[Path]] = field(default_factory=dict, repr=False, init=False)
    _indexed: bool = field(default=False, repr=False, init=False)

    def index(self) -> None:
        self._paths = discover_document_paths(self.corpus_root, self.scope, self.skip_suffixes)
        if not self._paths:
            raise ValueError(f"No documents under {self.corpus_root}")

        by_type: dict[BlockType, list[Path]] = {t: [] for t in BlockType}
        for p in self._paths:
            t = classify_document_path(p, self.peek_bytes, self.skip_suffixes)
            by_type[t].append(p)

        for t, items in by_type.items():
            if not items:
                continue
            if len(items) < self.min_per_type:
                raise ValueError(
                    f"BlockType {t.name} has {len(items)} document(s) under "
                    f"{self.corpus_root}; need at least {self.min_per_type}."
                )

        self._by_type = {t: v for t, v in by_type.items() if v}
        self._indexed = True

    def ensure_indexed(self) -> None:
        if not self._indexed:
            self.index()

    def iter_epoch_samples(self, num_epochs: int) -> Iterator[list[Path]]:
        for epoch in range(num_epochs):
            yield self.sample_epoch(epoch)

    def sample_epoch(self, epoch: int) -> list[Path]:
        self.ensure_indexed()

        rng = random.Random()
        if self.seed is not None:
            rng.seed(self.seed + epoch * 1_000_003)

        chosen: list[Path] = []
        seen: set[Path] = set()

        for t in sorted(self._by_type.keys(), key=lambda x: x.value):
            pool = [p for p in self._by_type[t] if p not in seen]
            pick = rng.sample(pool, self.min_per_type)
            for p in pick:
                seen.add(p)
                chosen.append(p)

        if self.sample_size is None:
            rest = [p for p in self._paths if p not in seen]
            rng.shuffle(rest)
            chosen.extend(rest)
            return chosen

        if self.sample_size < len(chosen):
            raise ValueError(
                f"sample_size={self.sample_size} is smaller than required "
                f"{len(chosen)} paths ({self.min_per_type} per type)."
            )

        rest = [p for p in self._paths if p not in seen]
        need = self.sample_size - len(chosen)
        take = min(need, len(rest))
        chosen.extend(rng.sample(rest, take))

        if len(chosen) < self.sample_size:
            raise ValueError(
                f"sample_size={self.sample_size} exceeds available documents "
                f"({len(self._paths)} under {self.corpus_root})."
            )

        return chosen

    @property
    def document_paths(self) -> list[Path]:
        self.ensure_indexed()
        return list(self._paths)

    @property
    def by_block_type(self) -> dict[BlockType, list[Path]]:
        self.ensure_indexed()
        return {t: list(v) for t, v in self._by_type.items()}


@dataclass
class BalancedGroupSampler:
    corpus_root: Path
    sample_size: int | None = None
    seed: int | None = None
    allow_repeats: bool = True
    skip_suffixes: frozenset[str] = field(default_factory=lambda: _DEFAULT_SKIP_SUFFIXES)
    _by_group: dict[str, list[Path]] = field(default_factory=dict, repr=False, init=False)
    _indexed: bool = field(default=False, repr=False, init=False)

    def index(self) -> None:
        root = self.corpus_root.resolve()
        if not root.is_dir():
            raise NotADirectoryError(self.corpus_root)

        by_group: dict[str, list[Path]] = {}
        for path in sorted(root.rglob("*")):
            if _should_skip_file(path, self.skip_suffixes):
                continue
            rel = path.relative_to(root)
            group = rel.parts[0] if len(rel.parts) > 1 else "__root__"
            by_group.setdefault(group, []).append(path)

        self._by_group = {group: paths for group, paths in by_group.items() if paths}
        if not self._by_group:
            raise ValueError(f"No documents under {self.corpus_root}")
        self._indexed = True

    def ensure_indexed(self) -> None:
        if not self._indexed:
            self.index()

    def sample_epoch(self, epoch: int) -> list[GroupedDocumentPath]:
        self.ensure_indexed()

        rng = random.Random()
        if self.seed is not None:
            rng.seed(self.seed + epoch * 1_000_003)

        groups = sorted(self._by_group.keys())
        counts = self._target_counts(groups)

        chosen: list[GroupedDocumentPath] = []
        for group_idx, group in enumerate(groups):
            pool = self._by_group[group]
            count = counts[group_idx]
            if count == 0:
                continue
            if count <= len(pool):
                picks = rng.sample(pool, count)
            elif self.allow_repeats:
                picks = [rng.choice(pool) for _ in range(count)]
            else:
                raise ValueError(
                    f"Requested {count} documents from group {group}, but only {len(pool)} are available"
                )
            chosen.extend(GroupedDocumentPath(group=group, path=path) for path in picks)

        rng.shuffle(chosen)
        return chosen

    def _target_counts(self, groups: list[str]) -> list[int]:
        num_groups = len(groups)
        if self.sample_size is None:
            per_group = min(len(self._by_group[group]) for group in groups)
            return [per_group] * num_groups

        if self.sample_size < num_groups:
            raise ValueError(
                f"sample_size={self.sample_size} is smaller than number of groups {num_groups}"
            )

        base, remainder = divmod(self.sample_size, num_groups)
        return [base + (1 if idx < remainder else 0) for idx in range(num_groups)]

    @property
    def by_group(self) -> dict[str, list[Path]]:
        self.ensure_indexed()
        return {group: list(paths) for group, paths in self._by_group.items()}

    @property
    def group_names(self) -> list[str]:
        self.ensure_indexed()
        return sorted(self._by_group.keys())

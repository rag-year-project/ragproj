"""Disk-backed exact MaxSim search over variable-length embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

_STORAGE_DTYPE = np.dtype("<f2")
_FORMAT = "cp5-multivector-v1"
_BlockScorer = Callable[[np.ndarray, list[int]], np.ndarray]


def _embeddings(
    vectors: np.ndarray, name: str, mask: np.ndarray | None = None
) -> np.ndarray:
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or not vectors.shape[1]:
        raise ValueError(f"{name} must be a matrix of shape [tokens, dimension]")
    if mask is not None:
        if mask.dtype != np.bool_ or mask.shape != (len(vectors),):
            raise ValueError(f"{name} mask must be a boolean array of shape [tokens]")
        vectors = vectors[mask]
    with np.errstate(over="ignore", invalid="ignore"):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError(
            f"{name} must contain at least one valid token and finite values"
        )
    return vectors


def maxsim_reference(
    query: np.ndarray,
    document: np.ndarray,
    *,
    query_mask: np.ndarray | None = None,
    document_mask: np.ndarray | None = None,
) -> float:
    """Score one page in float32, excluding tokens with a false mask."""
    query = _embeddings(query, "query", query_mask)
    document = _embeddings(document, "document", document_mask)
    if query.shape[1] != document.shape[1]:
        raise ValueError("query and document must have equal embedding dimensions")
    return float((query @ document.T).max(axis=1).sum())


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode(
            "utf-8"
        )
        + b"\n"
    )


def _write_bytes(path: Path, value: bytes) -> None:
    with path.open("wb") as file:
        file.write(value)
        file.flush()
        os.fsync(file.fileno())


def _publish_shard(draft: Path, target: Path) -> None:
    """Keep the completed draft while Windows briefly holds an open handle."""
    for attempt in range(16):
        try:
            draft.rename(target)
            return
        except OSError as error:
            if (
                getattr(error, "winerror", None) not in (5, 32, 33)
                or attempt == 15
                or target.exists()
            ):
                raise
            delay = min(0.1 * 2**attempt, 2.0)
            print(
                f"{target.name}: WinError {error.winerror}, "
                f"retry {attempt + 1}/15 in {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)


def _shard_sha256(
    path: Path,
    ids: list[str] | tuple[str, ...],
    offsets: list[int] | tuple[int, ...],
    dimension: int,
) -> str:
    digest = hashlib.sha256(
        _json_bytes({"ids": ids, "offsets": offsets, "dimension": dimension})
    )
    with path.open("rb") as file:
        return hashlib.file_digest(file, lambda: digest).hexdigest()


@dataclass(frozen=True)
class _Shard:
    path: Path
    ids: tuple[str, ...]
    offsets: tuple[int, ...]
    dimension: int
    sha256: str

    @classmethod
    def read(cls, directory: Path) -> _Shard:
        try:
            data = json.loads((directory / "shard.json").read_text(encoding="utf-8"))
            ids, offsets = data["ids"], data["offsets"]
            dimension, digest = data["dimension"], data["sha256"]
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(item, str) and item for item in ids)
                or len(set(ids)) != len(ids)
                or not isinstance(offsets, list)
                or len(offsets) != len(ids) + 1
                or not all(type(offset) is int for offset in offsets)
                or offsets[0] != 0
                or not all(left < right for left, right in pairwise(offsets))
                or type(dimension) is not int
                or dimension <= 0
                or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            ):
                raise ValueError("invalid shard metadata")
            return cls(
                directory / "vectors.npy", tuple(ids), tuple(offsets), dimension, digest
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid index shard {directory}") from error

    def vectors(self) -> np.ndarray:
        try:
            matrix = np.load(self.path, mmap_mode="r", allow_pickle=False)
            if not isinstance(matrix, np.memmap):
                if isinstance(matrix, np.lib.npyio.NpzFile):
                    matrix.close()
                raise TypeError("expected a memory-mapped NPY")
            if (
                matrix.dtype != _STORAGE_DTYPE
                or matrix.shape != (self.offsets[-1], self.dimension)
                or not matrix.flags.c_contiguous
                or matrix.offset + matrix.nbytes != self.path.stat().st_size
            ):
                raise ValueError("NPY layout does not match shard metadata")
            return matrix
        except (EOFError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"invalid index vectors in {self.path}") from error


def _score_blocks(query: np.ndarray, device: str) -> _BlockScorer:
    if device == "cpu":

        def score(matrix: np.ndarray, lengths: list[int]) -> np.ndarray:
            starts = np.cumsum([0, *lengths[:-1]], dtype=np.intp)
            return np.maximum.reduceat(query @ matrix.T, starts, axis=1).T

        return score

    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "CUDA search requires a CUDA-enabled PyTorch environment"
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA search requested but PyTorch cannot access CUDA")

    query_device = torch.as_tensor(query, dtype=torch.float32, device=device)

    def score(matrix: np.ndarray, lengths: list[int]) -> np.ndarray:
        with torch.inference_mode():
            documents = torch.as_tensor(matrix, dtype=torch.float32, device=device)
            dots = (query_device @ documents.T).T
            groups = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
            groups_device = (
                torch.as_tensor(groups, device=device).unsqueeze(1).expand_as(dots)
            )
            maxima = dots.new_full((len(lengths), len(query)), -float("inf"))
            maxima.scatter_reduce_(0, groups_device, dots, "amax")
            return maxima.cpu().numpy()

    return score


def _blocks(
    matrix: np.ndarray,
    offsets: tuple[int, ...],
    selected: list[int],
    block_size: int,
) -> Iterator[tuple[np.ndarray, list[int], list[int]]]:
    """Pack only selected ranges. Long pages span several blocks."""
    parts: list[np.ndarray] = []
    rows: list[int] = []
    lengths: list[int] = []
    remaining = block_size
    for row, index in enumerate(selected):
        begin, end = offsets[index : index + 2]
        while begin < end:
            size = min(remaining, end - begin)
            parts.append(matrix[begin : begin + size])
            rows.append(row)
            lengths.append(size)
            begin += size
            remaining -= size
            if remaining == 0:
                yield np.concatenate(parts, dtype=np.float32), rows, lengths
                parts, rows, lengths = [], [], []
                remaining = block_size
    if parts:
        yield np.concatenate(parts, dtype=np.float32), rows, lengths


class Index:
    """Append-only index snapshot. Reopen it to see another writer's updates."""

    def __init__(self, root: Path, identity: dict) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.root / "index.json"
        manifest = _json_bytes({"format": _FORMAT, "identity": identity})
        if not manifest_path.exists():
            if any(self.root.glob("shard-*")) and not manifest_path.exists():
                raise ValueError("index manifest is missing from an existing index")
            # Hard-link publishes the complete manifest without replacing an
            # existing manifest if another process won the initialization race.
            with tempfile.TemporaryDirectory(prefix=".manifest-", dir=self.root) as tmp:
                draft = Path(tmp) / manifest_path.name
                _write_bytes(draft, manifest)
                try:
                    os.link(draft, manifest_path)
                except FileExistsError:
                    pass
        if manifest_path.read_bytes() != manifest:
            raise ValueError(f"index identity or format mismatch in {manifest_path}")
        self._shards: list[_Shard] = []
        self._ids: set[str] = set()
        self._dimension: int | None = None
        for number, path in enumerate(sorted(self.root.glob("shard-*"))):
            if path.name != self._shard_name(number):
                raise ValueError(f"invalid index shard sequence at {path}")
            shard = _Shard.read(path)
            self._validate(shard.ids, shard.dimension)
            shard.vectors()  # Check the NPY header and length without reading its payload.
            self._register(shard)

    @property
    def ids(self) -> set[str]:
        """Return the IDs committed to this snapshot."""
        return self._ids.copy()

    def verify(self) -> None:
        """Audit the bytes of every committed shard against its stored hash."""
        for shard in self._shards:
            if (
                _shard_sha256(shard.path, shard.ids, shard.offsets, shard.dimension)
                != shard.sha256
            ):
                raise ValueError(f"index shard checksum mismatch in {shard.path}")

    @staticmethod
    def _shard_name(number: int) -> str:
        return f"shard-{number:08d}"

    def _validate(self, ids: list[str] | tuple[str, ...], dimension: int) -> None:
        if len(set(ids)) != len(ids) or self._ids.intersection(ids):
            raise ValueError("duplicate IDs are not allowed in an index")
        if self._dimension is not None and dimension != self._dimension:
            raise ValueError("embedding dimension disagrees with the index")

    def _register(self, shard: _Shard) -> None:
        self._shards.append(shard)
        self._ids.update(shard.ids)
        self._dimension = shard.dimension

    def append(self, ids: list[str], vectors: list[np.ndarray]) -> None:
        """Store a batch as one shard, publishing it only after both files are complete."""
        if len(ids) != len(vectors) or not ids:
            raise ValueError(
                "expected one embedding matrix per ID in a non-empty batch"
            )
        if not all(isinstance(page_id, str) and page_id for page_id in ids):
            raise ValueError("index IDs must be non-empty strings")
        embeddings = [_embeddings(matrix, "document") for matrix in vectors]
        dimension = embeddings[0].shape[1]
        if any(matrix.shape[1] != dimension for matrix in embeddings):
            raise ValueError("all batch embeddings must have the same dimension")
        self._validate(ids, dimension)
        offsets = [0]
        for matrix in embeddings:
            offsets.append(offsets[-1] + len(matrix))
        with np.errstate(over="ignore"):
            packed = np.concatenate(embeddings, dtype=_STORAGE_DTYPE)
        if not np.isfinite(packed).all():
            raise ValueError("document embeddings overflow float16 index storage")

        target = self.root / self._shard_name(len(self._shards))
        with tempfile.TemporaryDirectory(prefix=".batch-", dir=self.root) as tmp:
            draft = Path(tmp)
            vector_path = draft / "vectors.npy"
            with vector_path.open("wb") as file:
                np.save(file, packed, allow_pickle=False)
                file.flush()
                os.fsync(file.fileno())
            checksum = _shard_sha256(vector_path, ids, offsets, dimension)
            _write_bytes(
                draft / "shard.json",
                _json_bytes(
                    {
                        "ids": ids,
                        "offsets": offsets,
                        "dimension": dimension,
                        "sha256": checksum,
                    }
                ),
            )
            # Same-filesystem directory rename publishes the shard atomically.
            # A stale writer encounters a non-empty destination and must reopen.
            _publish_shard(draft, target)
        self._register(
            _Shard(
                target / vector_path.name,
                tuple(ids),
                tuple(offsets),
                dimension,
                checksum,
            )
        )

    def search(
        self,
        query: np.ndarray,
        k: int,
        allowed: set[str] | None = None,
        device: str = "cpu",
        block_size: int = 2048,
    ) -> list[tuple[str, float]]:
        """Return up to k matches, breaking score ties by ID in ascending order."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive number of document tokens")
        if device != "cpu" and re.fullmatch(r"cuda(?::[0-9]+)?", device) is None:
            raise ValueError("device must be cpu, cuda or cuda:N")
        query = _embeddings(query, "query")
        if self._dimension is not None and query.shape[1] != self._dimension:
            raise ValueError("query dimension disagrees with the index")
        if (
            k == 0
            or not self._ids
            or (allowed is not None and self._ids.isdisjoint(allowed))
        ):
            return []

        score_block = _score_blocks(query, device)
        scores: list[tuple[str, float]] = []
        for shard in self._shards:
            selected = [
                i
                for i, page_id in enumerate(shard.ids)
                if allowed is None or page_id in allowed
            ]
            if not selected:
                continue
            maxima = np.full((len(selected), len(query)), -np.inf, dtype=np.float32)
            for block, rows, lengths in _blocks(
                shard.vectors(), shard.offsets, selected, block_size
            ):
                maxima[rows] = np.maximum(maxima[rows], score_block(block, lengths))
            totals = maxima.sum(axis=1)
            if not np.isfinite(totals).all():
                raise ValueError(f"non-finite scores for shard {shard.path}")
            scores.extend(
                (shard.ids[i], float(score)) for i, score in zip(selected, totals)
            )
        return sorted(scores, key=lambda match: (-match[1], match[0]))[:k]

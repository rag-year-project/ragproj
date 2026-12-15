"""Постраничный dense-индекс и поиск с единым косинусным ранжированием."""

from collections.abc import Mapping, Sequence
from hashlib import file_digest
from pathlib import Path
from re import fullmatch
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from yearproj.corpus.corpus_loader import Page
from yearproj.evaluation.retrieval_metrics import PageKey

from .dense_encoder import E5, EncoderSpec
from .lexical_retrieval import SearchResult, _LexicalCorpus, _rank_pages
from .retrieval_contract import RankedHit
from .staged_retrieval import Query

E5_ARCHIVE_SHA256 = "a70c30a8bf26912d2b36b5edac14885743ae45f4ab82bf066d94605b459bea73"
CORPUS_V2_SHA256 = "ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73"


class EmbeddingEncoder(Protocol):
    """Минимальная операция кодирования запроса с идентичностью модели."""

    spec: EncoderSpec

    def encode_query(self, text: str) -> NDArray[np.float32]:
        """Вернуть вектор одного запроса той же размерности, что у страниц."""
        ...


def sha256_file(path: Path) -> str:
    """Посчитать SHA-256 артефакта без загрузки целого файла в память."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def normalize_rows(vectors: NDArray, *, dimension: int) -> NDArray[np.float32]:
    """Проверить матрицу и нормировать её строки L2 с защитой от переполнения."""
    if (vectors.ndim != 2 or vectors.shape[1] != dimension or vectors.shape[0] == 0
            or vectors.dtype.kind not in "fiu" or not np.isfinite(vectors).all()):
        raise ValueError("Некорректная размерность или значение эмбеддинга")
    wide = vectors.astype(np.float64)
    scale = np.max(np.abs(wide), axis=1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Нулевой эмбеддинг")
    wide /= scale
    wide /= np.linalg.norm(wide, axis=1, keepdims=True)
    return wide.astype(np.float32)


class EmbeddingIndex:
    """Проверенный индекс физических страниц в одной системе координат."""

    def __init__(self, spec: EncoderSpec, pages: Sequence[Page], vectors: NDArray, *,
                 known_docs: frozenset[str], historical_revision: bool = False) -> None:
        """Зафиксировать порядок строк и единожды нормировать векторы страниц."""
        if vectors.ndim != 2 or len(pages) != len(vectors):
            raise ValueError("Число страниц и строк эмбеддингов не совпадает")
        if any(not isinstance(page.doc_id, str) or not fullmatch(r"MAN-[1-9][0-9]*", page.doc_id)
               or type(page.page_num) is not int or page.page_num < 1 for page in pages):
            raise ValueError("Некорректный ключ физической страницы")
        keys = {(page.doc_id, page.page_num) for page in pages}
        if len(keys) != len(pages) or not {doc for doc, _ in keys} <= known_docs:
            raise ValueError("Дублированная страница или неизвестный MAN")
        self.spec = spec
        self.historical_revision = historical_revision
        self.corpus = _LexicalCorpus(tuple(pages), known_docs, 0)
        self.vectors = normalize_rows(vectors, dimension=spec.dimension)
        self.vectors.flags.writeable = False

    @classmethod
    def load(cls, path: Path, spec: EncoderSpec, pages: Mapping[PageKey, Page], *,
             eligible: frozenset[PageKey], corpus_sha256: str) -> "EmbeddingIndex":
        """Сверить метаданные архива, физические ключи и одинаковое покрытие моделей.

        Исторический архив принимается только при закреплённом хеше файла и корпуса.
        Из него выбираются те же страницы, что использовались для нового индекса.
        """
        if not eligible or not eligible <= pages.keys():
            raise ValueError("Набор допустимых страниц пуст или выходит за пределы корпуса")
        with np.load(path, allow_pickle=False) as archive:
            if not {"doc_ids", "page_nums", "embeddings"} <= set(archive.files):
                raise ValueError("Архив не содержит физические ключи и векторы")
            legacy = "model_id" not in archive.files
            if legacy:
                if (spec != E5 or corpus_sha256 != CORPUS_V2_SHA256
                        or sha256_file(path) != E5_ARCHIVE_SHA256):
                    raise ValueError("Неизвестный исторический архив или несовместимая модель")
            else:
                metadata = {"model_id": spec.model_id, "revision": spec.revision,
                            "max_tokens": spec.max_tokens, "passage_prefix": spec.passage_prefix,
                            "corpus_sha256": corpus_sha256}
                if any(key not in archive.files or archive[key].shape != ()
                       or archive[key].item() != value for key, value in metadata.items()):
                    raise ValueError("Архив несовместим с моделью, ревизией, корпусом или подготовкой текста")
            docs, nums, vectors = (archive[key] for key in ("doc_ids", "page_nums", "embeddings"))
            if (docs.ndim != 1 or nums.ndim != 1 or docs.dtype.kind != "U"
                    or nums.dtype.kind not in "iu" or len(docs) != len(nums)):
                raise ValueError("Некорректные физические ключи архива")
            keys = [(str(doc), int(num)) for doc, num in zip(docs, nums, strict=True)]
            if len(keys) != len(set(keys)) or not set(keys) <= pages.keys():
                raise ValueError("Архив содержит повторы или страницы вне корпуса")
            if (vectors.ndim != 2 or len(keys) != len(vectors) or not eligible <= set(keys)
                    or (not legacy and set(keys) != eligible)):
                raise ValueError("Неполное или несовместимое покрытие страниц")
            present = [ix for ix, key in enumerate(keys) if key in eligible]
            excluded = [ix for ix, key in enumerate(keys) if key not in eligible]
            if excluded:
                # Две исключённые исторические строки тоже должны быть корректны.
                normalize_rows(vectors[excluded], dimension=spec.dimension)
            index = cls(spec, [pages[keys[ix]] for ix in present], vectors[present],
                        known_docs=frozenset(doc for doc, _ in pages), historical_revision=legacy)
        return index


class DenseRetriever:
    """Косинусный поиск с общим фильтром, top-k и детерминированными рангами."""

    def __init__(self, index: EmbeddingIndex, encoder: EmbeddingEncoder) -> None:
        """Связать энкодер и соответствующие ему векторы страниц."""
        if encoder.spec != index.spec:
            raise ValueError("Индекс и энкодер должны использовать одну конфигурацию")
        self.index = index
        self.encoder = encoder

    def search_pages(self, text: str, *, top_k: int = 10, doc_id: str | None = None,
                     allowed_docs: frozenset[str] | None = None) -> list[SearchResult]:
        """Вернуть исходный текст и оценки страниц, включая отрицательный cosine."""
        if not isinstance(text, str):
            raise TypeError("Запрос должен быть строкой")
        if doc_id is not None and not isinstance(doc_id, str):
            raise TypeError("doc_id должен быть строкой")
        if allowed_docs is not None and not isinstance(allowed_docs, (set, frozenset)):
            raise TypeError("allowed_docs должен быть множеством")
        candidates = self.index.corpus.candidates(top_k, doc_id, allowed_docs)
        if not candidates or not text.strip():
            return []
        query = np.asarray(self.encoder.encode_query(text))
        if query.ndim != 1:
            raise ValueError("Энкодер должен вернуть один вектор запроса")
        normalized = normalize_rows(query[None, :], dimension=self.index.spec.dimension)[0]
        scores = np.clip(self.index.vectors[candidates] @ normalized, -1.0, 1.0)
        return _rank_pages(
            ((self.index.corpus.pages[ix], float(value)) for ix, value in zip(candidates, scores, strict=True)),
            top_k,
        )

    def search(self, query: Query, *, allowed_docs: frozenset[str], top_k: int) -> tuple[RankedHit, ...]:
        """Адаптировать результаты к существующему интерфейсу второго этапа."""
        return tuple(RankedHit(hit.doc_id, hit.page_num, hit.score, hit.page_id)
                     for hit in self.search_pages(query.text, allowed_docs=allowed_docs, top_k=top_k))

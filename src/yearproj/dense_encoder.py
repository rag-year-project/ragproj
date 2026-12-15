"""Закреплённые модели и модельно-зависимая подготовка строк для dense-поиска."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EncoderSpec:
    """Идентичность и правила подготовки текста для одного энкодера."""

    model_id: str
    revision: str
    dimension: int
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""

    def prepare(self, text: str, *, query: bool) -> str:
        """Добавить префикс модели, сохраняя технические термины и коды."""
        return (self.query_prefix if query else self.passage_prefix) + text.strip()


E5 = EncoderSpec("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
                 384, 512, "query: ", "passage: ")
BGE_M3 = EncoderSpec("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024, 8192)
MODELS = {"e5": E5, "bge-m3": BGE_M3}


class SentenceEncoder:
    """Один лениво создаваемый экземпляр Sentence Transformers для dense-векторов."""

    def __init__(self, spec: EncoderSpec, *, device: str = "cpu",
                 model_dir: Path | None = None, offline: bool = False) -> None:
        """Зафиксировать модель; при локальном снимке его ревизию сверяет оператор."""
        self.spec = spec
        self.device = device
        self.model_dir = model_dir
        self.offline = offline
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Однократно загрузить веса, отключив исполнение удалённого кода."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"revision": self.spec.revision} if self.model_dir is None else {}
            model = SentenceTransformer(
                self.spec.model_id if self.model_dir is None else str(self.model_dir),
                device=self.device, local_files_only=self.offline or self.model_dir is not None,
                trust_remote_code=False, **kwargs,
            )
            if (model.get_sentence_embedding_dimension() != self.spec.dimension
                    or model.max_seq_length != self.spec.max_tokens):
                raise ValueError("Размерность или лимит энкодера расходятся с закреплённой конфигурацией")
            self._model = model
        return self._model

    def encode_query(self, text: str) -> NDArray[np.float32]:
        """Вернуть один вектор запроса с предусмотренной моделью подготовкой."""
        batch = [self.spec.prepare(text, query=True)]
        return self._encode(batch, batch_size=1)[0]

    def encode_passages(self, texts: Sequence[str], *, batch_size: int) -> NDArray[np.float32]:
        """Кодировать только dense-представление физических страниц."""
        return self._encode([self.spec.prepare(text, query=False) for text in texts], batch_size=batch_size)

    def _encode(self, texts: list[str], *, batch_size: int) -> NDArray[np.float32]:
        """Получить float32, оставляя общую нормализацию индексу и ретриверу."""
        return np.asarray(self.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=False, show_progress_bar=False,
        ), dtype=np.float32)

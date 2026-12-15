"""Журнал прогона с проверкой конфигурации, единственным писателем и возобновлением."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Self


def file_sha256(path: Path) -> str:
    """Вычислить SHA-256 файла без загрузки всего файла в память."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration_key(config: dict) -> str:
    """Хешировать параметры и входы независимо от порядка полей словаря."""
    data = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def runtime_identity(path: Path | None, *, resume: bool) -> dict | None:
    """Проверить наличие закреплённого runtime для безопасного возобновления."""
    if path is None:
        if resume:
            raise ValueError(
                "--resume требует --runtime-manifest с идентификаторами весов и backend"
            )
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or any(
        not isinstance(manifest.get(key), str) or not manifest[key].strip()
        for key in ("model_revision", "backend_revision", "chat_template")
    ):
        raise ValueError(
            "Манифест runtime должен содержать ревизии модели и backend и chat_template"
        )
    weights = manifest.get("weights")
    if (
        not isinstance(weights, dict)
        or not weights
        or any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in weights.values()
        )
    ):
        raise ValueError("В runtime ожидается weights с SHA-256 каждого GGUF-файла")
    return manifest


class RunJournal:
    """Записывать один результат на вопрос, включая технические сбои."""

    def __init__(self, path: Path, config: dict, *, resume: bool = False) -> None:
        self.path = path
        self.config = config
        self.key = configuration_key(config)
        self.resume = resume
        self.rows: dict[str | None, dict] = {}

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a+b" if self.resume else "x+b")
        try:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._stream.seek(0)
            while raw := self._stream.readline():
                if not raw.endswith(b"\n"):
                    # Процесс мог завершиться во время записи последней строки.
                    self._stream.truncate(self._stream.tell() - len(raw))
                    break
                row = json.loads(raw)
                if (
                    row.get("run_key") != self.key
                    or row.get("run_configuration") != self.config
                ):
                    raise ValueError(
                        f"Конфигурация не совпадает с журналом {self.path}"
                    )
                key = row["q_id"]
                if key in self.rows:
                    raise ValueError(f"Повторный ID в журнале {self.path}: {key}")
                self.rows[key] = row
        except BaseException:
            self._stream.close()
            raise
        return self

    def __exit__(self, *unused) -> None:
        self._stream.close()

    def append(self, row: dict) -> None:
        """Сохранить и синхронизировать запись сразу после обработки вопроса."""
        key = row["q_id"]
        if key in self.rows:
            raise ValueError(f"Результат для {key} уже записан")
        saved = {**row, "run_key": self.key, "run_configuration": self.config}
        self._stream.write((json.dumps(saved, ensure_ascii=False) + "\n").encode())
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self.rows[key] = saved

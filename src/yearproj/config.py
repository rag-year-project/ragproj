"""Загрузка закреплённого корпуса без зависимости от истории Git."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

RELEASE = "corpus-v2-e7.1"
BASE_URL = f"https://github.com/rag-year-project/ragproj/releases/download/{RELEASE}"
ASSETS = json.loads(Path(__file__).with_name("assets.json").read_bytes())
LEXICAL_CONFIG = Path(__file__).with_name("lexical_v3.json")


def corpus_dir() -> Path:
    """Определить каталог релиза по окружению текущего запуска."""
    return Path(os.getenv("YEARPROJ_CACHE", Path.home() / ".cache/yearproj")) / RELEASE


CORPUS_DIR = corpus_dir()


def _check(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Не совпала контрольная сумма SHA-256 файла {path}")


def _verify(root: Path) -> None:
    for name, digest in ASSETS["files"].items():
        _check(root / name, digest)


def prepare(root: Path = CORPUS_DIR, archive: Path | None = None) -> None:
    """Установить данные целиком. Существующий набор проверяется без сети."""
    if root.exists():
        _verify(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "data"
        if archive is None:
            archive = Path(tmp) / ASSETS["archive"]
            with urlopen(f"{BASE_URL}/{archive.name}", timeout=90) as response:
                with archive.open("xb") as target:
                    shutil.copyfileobj(response, target)
        _check(archive, ASSETS["sha256"])
        try:
            with ZipFile(archive) as bundle:
                if sorted(bundle.namelist()) != sorted(ASSETS["files"]):
                    raise ValueError("Состав архива отличается от манифеста")
                for name in ASSETS["files"]:
                    dest = stage / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(name) as source, dest.open("xb") as target:
                        shutil.copyfileobj(source, target)
        except BadZipFile as exc:
            raise ValueError("Повреждён архив корпуса") from exc
        _verify(stage)
        try:
            stage.rename(root)
        except OSError:
            if not root.is_dir():
                raise
            _verify(root)  # Другой процесс мог закончить установку первым.

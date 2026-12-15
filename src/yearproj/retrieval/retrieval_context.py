"""Внешние метаданные моделей для постраничного поиска.

Точные псевдонимы читаются из выпуска данных. Эталон оценочного набора
в этот модуль не передаётся. Одинаковый ключ может иметь несколько PDF.
"""

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from yearproj.corpus.corpus_loader import Document

_CODE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", re.IGNORECASE)


def model_key(label: str) -> str:
    """Свернуть регистр и разделители без склейки разных алфавитов."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", label).casefold()
                   if ch.isalnum())


def exact_model_pattern(key: str) -> re.Pattern[str]:
    """Найти точный ключ с вариантами разделителей и границами слова."""
    return re.compile(r"(?<!\w)" + r"[\W_]*".join(map(re.escape, key)) + r"(?!\w)")


@dataclass(frozen=True)
class Device:
    """Поисковый паспорт одной инструкции и его статус пригодности."""

    brand: str
    category: str
    model: str
    aliases: tuple[str, ...]
    status: str
    usable: bool


@dataclass(frozen=True)
class DeviceCatalog:
    """Метаданные корпуса и точный обратный индекс обозначений."""

    devices: dict[str, Device]
    keys: dict[str, frozenset[str]]

    def identify(self, designation: str, *, brand: str = "") -> frozenset[str]:
        """Вернуть все совпадения полного обозначения, без нечёткого поиска."""
        return frozenset(doc_id for doc_id in self.keys.get(model_key(designation), ())
                         if self.devices[doc_id].usable
                         and (not brand or model_key(self.devices[doc_id].brand) == model_key(brand)))

    def filter(self, *, brand: str = "", category: str = "") -> frozenset[str] | None:
        """Получить совпадающие паспорта. Пустое/неизвестное условие оставляет глобальный поиск."""
        if not brand and not category:
            return None
        selected = frozenset(doc_id for doc_id, device in self.devices.items()
                             if device.usable
                             and (not brand or model_key(device.brand) == model_key(brand))
                             and (not category or model_key(device.category) == model_key(category)))
        return selected or None


def load_devices(metadata: Path, model_keys: Path, documents: Mapping[str, Document]) -> DeviceCatalog:
    """Проверить охват метаданных, ключи и физический объём инструкций.

    Отдельный буквенно-цифровой код из поля модели включается как буквальный
    вариант записи, но не доказывает, что соседние суффиксы совместимы.
    """
    rows = json.loads(metadata.read_bytes())
    published = json.loads(model_keys.read_bytes())
    devices = {}
    declared: defaultdict[str, set[str]] = defaultdict(set)
    codes: defaultdict[str, set[str]] = defaultdict(set)
    for row in rows:
        doc_id = row["doc_id"]
        if doc_id not in documents or doc_id in devices:
            raise ValueError(f"Неизвестный или повторный паспорт {doc_id}")
        if type(row["physical_page_count"]) is not int or row["physical_page_count"] != documents[doc_id].pages_count:
            raise ValueError(f"Неверный объём паспорта {doc_id}")
        info = Device(row["brand"], row["category"], row["model"], tuple(row["verified_aliases"]),
                      row["source_status"], row["usable_as_filter"])
        if not all(isinstance(value, str) and value.strip()
                   for value in (info.brand, info.category, info.model, info.status, *info.aliases)):
            raise ValueError(f"Неполный поисковый паспорт {doc_id}")
        if type(info.usable) is not bool or model_key(info.brand) != row["brand_key"]:
            raise ValueError(f"Некорректный статус или ключ бренда {doc_id}")
        devices[doc_id] = info
        if info.usable:
            for key in row["model_keys"]:
                if not key or model_key(key) != key:
                    raise ValueError(f"Неканонический ключ модели {key!r}")
                declared[key].add(doc_id)
            for code in _CODE.findall(info.model):
                key = model_key(code)
                if len(key) >= 5 and any(c.isalpha() for c in key) and any(c.isdigit() for c in key):
                    codes[key].add(doc_id)
    if set(devices) != set(documents):
        raise ValueError("Метаданные не покрывают весь манифест")
    if dict(declared) != {key: set(ids) for key, ids in published.items()}:
        raise ValueError("Паспорт и обратный индекс моделей расходятся")
    for key, doc_ids in codes.items():
        declared[key].update(doc_ids)
    return DeviceCatalog(devices, {key: frozenset(value) for key, value in declared.items()})

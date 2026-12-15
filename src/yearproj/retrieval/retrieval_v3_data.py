"""Чтение и проверка зафиксированных поисковых артефактов v2.2/v2.3."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from yearproj.corpus.corpus_loader import Corpus, load_corpus

PageKey = tuple[str, int]


def read_jsonl(path: Path) -> list[dict]:
    """Прочитать JSONL опубликованного выпуска без изменения записей."""
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def verify_checksums(path: Path, replacements: dict[str, Path] | None = None) -> None:
    """Подтвердить байтовые контрольные суммы файлов по опубликованному списку."""
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, filename = line.split(maxsplit=1)
        filename = filename.lstrip("*")
        artifact = (replacements or {}).get(filename, path.parent / filename)
        with artifact.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 не совпадает: {artifact}")


def check_expansions(original: Corpus, expanded: Corpus, rows: list[dict]) -> None:
    """Проверить ключи физических страниц и границу исходного текста E7."""
    originals = {(page.doc_id, page.page_num): page for page in original.pages}
    expansions = {(row["doc_id"], row["page_num"]): row for row in rows}
    if len(expansions) != len(rows):
        raise ValueError("Дублированная запись расширения E7")
    if original.documents != expanded.documents or len(originals) != len(expanded.pages):
        raise ValueError("E7 изменил состав корпуса")
    changed = set()
    for page in expanded.pages:
        key = page.doc_id, page.page_num
        source = originals[key]
        if source.page_id != page.page_id:
            raise ValueError(f"E7 изменил page_id {key}")
        if page.text == source.text:
            continue
        changed.add(key)
        row = expansions.get(key, {})
        end = row.get("original_text_end")
        digest = hashlib.sha256(source.text.encode("utf-8")).hexdigest()
        if (end != len(source.text) or page.text[:end] != source.text
                or row.get("original_sha256") != digest or row.get("page_id") != source.page_id
                or row.get("added_char_count") != len(page.text) - end):
            raise ValueError(f"E7 изменил исходный текст страницы {key}")
    if changed != expansions.keys():
        raise ValueError("Список расширений E7 не совпадает с изменёнными страницами")


def _references(value: object, doc_id: str = "") -> Iterator[tuple[PageKey, str]]:
    """Найти вложенные ссылки на физические страницы с локальным ID документа."""
    if isinstance(value, dict):
        doc_id = value.get("doc_id", doc_id)
        if value.get("page_id") is not None and "page_num" in value:
            yield (doc_id, value["page_num"]), value["page_id"]
        for child in value.values():
            yield from _references(child, doc_id)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child, doc_id)


@dataclass(frozen=True)
class Release:
    """Проверенные страницы, профили и опубликованные поисковые признаки."""

    original: Corpus
    expanded: Corpus
    profiles: dict[str, dict]
    model_keys: dict[str, list[dict]]
    sections: dict[PageKey, tuple[str, ...]]
    matrix: tuple[dict, ...]
    applicability: tuple[dict, ...]
    relations: tuple[dict, ...]
    lexicon: tuple[dict, ...]
    languages: dict[str, frozenset[str]]


def load_release(root: Path, *, expanded_snapshot: Path | None = None) -> Release:
    """Сверить выпуски; после PR №11 можно указать каталог восстановленного E7."""
    v2, profiles_root, expanded_root = (root / f"v{version}" for version in ("2", "2_2", "2_3"))
    for snapshot in (v2, profiles_root, profiles_root / "delonghi_pilot"):
        verify_checksums(snapshot / "SHA256SUMS")
    restored = expanded_snapshot or expanded_root
    verify_checksums(expanded_root / "SHA256SUMS", {
        name: restored / name for name in ("corpus_manifest.json", "corpus_pages.jsonl")
    })
    original, expanded = (
        load_corpus(snapshot / "corpus_manifest.json", snapshot / "corpus_pages.jsonl")
        for snapshot in (v2, restored)
    )
    check_expansions(original, expanded, read_jsonl(expanded_root / "page_expansions.jsonl"))

    profiles = {}
    for row in read_jsonl(profiles_root / "manual_profiles.jsonl"):
        doc_id = row["doc_id"]
        if (doc_id in profiles or type(row["eligible_for_index"]) is not bool
                or row["physical_page_count"] != original.documents[doc_id].pages_count):
            raise ValueError(f"Несогласованный профиль {doc_id}")
        profiles[doc_id] = row
    if set(profiles) != set(original.documents):
        raise ValueError("Паспорта не покрывают весь манифест v2")

    models = json.loads((profiles_root / "model_index.json").read_bytes())
    section_rows = read_jsonl(expanded_root / "section_mapping.jsonl")
    matrix = read_jsonl(expanded_root / "device_feature_matrix.jsonl")
    applicability = read_jsonl(expanded_root / "feature_applicability.jsonl")
    relations = read_jsonl(expanded_root / "document_relations.jsonl")
    lexicon = json.loads((expanded_root / "technical_lexicon.json").read_bytes())
    page_ids = {(page.doc_id, page.page_num): page.page_id for page in original.pages}
    for key, page_id in _references([list(profiles.values()), models, section_rows,
                                     matrix, applicability, relations, lexicon]):
        if page_ids.get(key) != page_id:
            raise ValueError(f"Неразрешённая ссылка {key}: {page_id}")
    for row in relations:
        if not set(row["doc_ids"]) <= profiles.keys():
            raise ValueError(f"Неизвестный документ в связи {row['relation_id']}")
    for entries in models["keys"].values():
        if any(not profiles[item["doc_id"]]["eligible_for_index"] for item in entries):
            raise ValueError("В индекс моделей попал исключённый профиль")

    sections = defaultdict(set)
    for row in section_rows:
        # Диапазон уже разрешён до конкретной физической страницы в выпуске.
        if row["confidence"] == "high":
            sections[row["doc_id"], row["page_num"]].update(row["section_path"])
    metadata = json.loads((v2 / "document_metadata.json").read_bytes())
    languages = {row["doc_id"]: frozenset(row["languages_with_evidence"]) for row in metadata}
    return Release(original, expanded, profiles, models["keys"],
                   {key: tuple(sorted(titles)) for key, titles in sections.items()},
                   tuple(matrix), tuple(applicability), tuple(relations), tuple(lexicon), languages)

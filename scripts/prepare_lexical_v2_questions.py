"""Восстановить контекст по архивным URL и двум карточкам mcgrp.

Исходный CSV используется для q_id и дословной формулировки. Его doc_id,
страницы и статус эталона не читаются при выборе товарных метаданных.
"""

import argparse
import csv
import re
from pathlib import Path
from urllib.parse import urlsplit


_CARDS = {
    "dukhovoy-shkaf-elektricheskiy-bosch-hba-534eb3": ("Bosch", "HBA 534EB3", "духовой шкаф"),
    "vstraivayemyy-dukhovoy-shkaf-bosch-hjg852ys0": ("Bosch", "HJG852YS0", "духовой шкаф"),
    "kofemashina-delonghi-ecam38085-sb": ("DeLonghi", "ECAM380.85.SB", "кофемашина"),
    "kofemashina-delonghi-magnifica-start-ecam22060-b-chernyy": ("DeLonghi", "ECAM220.60.B", "кофемашина"),
    "espresso-kofemashina-delonghi-magnifica-start-ecam220-30-sb-1692607338": ("DeLonghi", "ECAM220.30.SB", "кофемашина"),
    "avtomatiseskaya-kofemashina-delonghi-ecam45055-g-eletta-explore-tsvet-chernyy": ("DeLonghi", "ECAM450.55.G", "кофемашина"),
}
_LIVE = {"892873": "Как заварить кофе с программой то го машина 450 55s Delonghi ECAM 450.55.S",
         "872949": "Тест полоска нашей воды с крана показала четыре зеленых квадрата какой уровень н... Delonghi ECAM 450.55.S"}
_CATEGORY = {"духовой шкаф": re.compile(r"духовк|духов\w*\s+шкаф", re.I),
             "кофемашина": re.compile(r"кофемашин", re.I)}


def adapt(q_id: str, question: str, url: str) -> dict[str, str]:
    """Добавить контекст с отдельным происхождением и уровнем проверки."""
    source = urlsplit(url)
    path = source.path.strip("/").split("/")
    if source.hostname == "mcgrp.ru" and path[:2] == ["question", "view"]:
        brand, model, category = "DeLonghi", "ECAM450.55.S", "кофемашина"
        evidence = _LIVE[path[2].split("-", 1)[0]]
        provenance, status = "source_page_title", "source_verified"
    else:
        brand, model, category = _CARDS[path[1]]
        evidence = path[1]
        provenance, status = "eda_snapshot_source_url_slug", "url_only"
    brand_in_question = bool(re.search(r"delonghi|de['’]longhi|\bbosch\b", question, re.I))
    category_in_question = bool(_CATEGORY[category].search(question))
    unchanged = q_id in {"7", "12"}
    brand_text = question if unchanged or brand_in_question else f"{brand}. {question}"
    category_text = (brand_text if unchanged or category_in_question
                     else f"{category.capitalize()}. {brand_text}")
    conflict = q_id == "12" and "ecam220.60.b" in question.casefold() and model == "ECAM220.30.SB"
    if conflict:
        model_status = "source_question_conflict"
    else:
        model_status = status
    device_text = (question if unchanged else f"{brand} {model}. {question}")
    return {
        "q_id": q_id, "question_original": question,
        "question_with_brand": brand_text, "question_with_brand_category": category_text,
        "question_with_device": device_text, "brand": brand,
        "brand_source": "question_text" if brand_in_question else provenance,
        "brand_status": "explicit_in_question" if brand_in_question else status,
        "category": category, "category_source": "question_text" if category_in_question else provenance,
        "category_status": "explicit_in_question" if category_in_question else status,
        "model": model, "model_source": provenance, "model_status": model_status,
        "product_name": f"{category.capitalize()} {brand} {model}",
        "product_name_source": provenance, "product_name_status": status,
        "source_url": url, "product_locator_or_title": evidence,
    }


def main() -> None:
    """Сверить дословный архив вопросов и записать отдельные варианты CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.snapshot.open(encoding="utf-8-sig", newline="") as handle:
        snapshot = {row["question_id"]: (row["question"], row["source"])
                    for row in csv.DictReader(handle)}
    with args.benchmark.open(encoding="utf-8", newline="") as handle:
        questions = list(csv.DictReader(handle))
    rows = []
    for row in questions:
        question, link = snapshot[row["q_id"]]
        if row["question"] != question:
            raise ValueError(f"Источники расходятся у вопроса {row['q_id']}")
        rows.append({**adapt(row["q_id"], question, link),
                     "annotation_status": row["annotation_status"]})
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

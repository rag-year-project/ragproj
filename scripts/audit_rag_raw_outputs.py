"""Воспроизводимая офлайн-диагностика сырых ответов архивного GPU-прогона."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ARCHIVE = Path("reports/rag_gpu_iteration")
MANIFEST = Path("data/jsons/v2/corpus_manifest.json")
PAGES = Path("data/jsons/v2/corpus_pages.jsonl")
OUTPUT = Path("reports/rag_generation_finalization")
TEXT_FIELD = re.compile(r'"text"\s*:\s*("(?:[^"\\]|\\.)*")')
WORD_FIELD = r'"%s"\s*:\s*"([^"\\]*)"'


# Каждая строка требует одновременно совпадения утверждения и фрагмента в реально
# переданном контексте. Допустимые MAN относятся к исходному вопросу или Gold.
@dataclass(frozen=True)
class Anchor:
    name: str
    doc: str
    claim: str
    source: str


ANCHORS = {
    "5": (
        Anchor(
            "режим молотого кофе",
            "MAN-62",
            r"(можно использ\w*|допуска\w*|можно готов\w*).{0,45}молот\w* кофе",
            r"приготовление кофе из предварительно молотого кофе",
        ),
        Anchor(
            "не более одной мерной ложки",
            "MAN-62",
            r"(одн[ауой]+|1) мерн\w+ ложк",
            r"никогда не засыпайте более одной мерной ложки",
        ),
    ),
    "6": (
        Anchor(
            "настройка температуры",
            "MAN-62",
            r"(настрой\w*|настра\w*|задан\w*|регулир\w*).{0,28}температур|температур.{0,30}(высок|настрой|настра)",
            r"задана слишком низкая температура|температура кофе.{0,45}(низк|средн|высок)",
        ),
        Anchor(
            "прогрев чашки",
            "MAN-62",
            r"(прогре\w*|нагре\w*|подогре\w*|ополаск\w*)\s+чашк|чашк.{0,35}(прогре|нагре|подогре|ополаск)",
            r"подогрейте чашки|чашки не были предварительно нагреты",
        ),
        Anchor(
            "прогрев ополаскиванием",
            "MAN-62",
            r"(нагре\w*|прогре\w*).{0,60}ополаскиван|ополаскиван.{0,60}(нагре|прогре)",
            r"нагрейте.{0,55}ополаскиван|внутренняя система машины охла.{0,65}ополаскиван",
        ),
    ),
    "8": (
        Anchor(
            "узел съёмный",
            "MAN-70",
            r"(заварочн\w+ (узел|блок).{0,36}(с[ъь]емн|вынима|снима|вынут)|вынима\w*.{0,18}заварочн\w+ (узел|блок))",
            r"потяните заварочный узел наружу",
        ),
        Anchor(
            "снимать только после выключения",
            "MAN-70",
            r"(только при выключ|нельзя вынима\w*.{0,15}(когда|при) (прибор )?включ|после (его |полного )?(отключ|выключ))",
            r"нельзя вынимать, когда прибор включен",
        ),
        Anchor(
            "кнопки расцепления",
            "MAN-70",
            r"две цветн\w+ кноп\w+ расцепления",
            r"две цветные кнопки расцепления",
        ),
        Anchor("фиксация PUSH", "MAN-70", r"push", r"push до щелчка"),
    ),
    "10": (
        Anchor(
            "удерживать кнопку молочного напитка",
            "MAN-70",
            r"(удержива\w*|нажм\w*).{0,48}кнопк.{0,42}молочн|удержива\w*.{0,45}молочн",
            r"удерживайте кнопку, относящуюся к молочному",
        ),
        Anchor(
            "переход между компонентами",
            "MAN-70",
            r"(перв\w+ компонент\w*.{0,58}втор\w+ компонент|одн\w+ компонент\w*.{0,40}друг\w*)",
            r"прекратится подача первого компонента и начнется подача второго",
        ),
        Anchor(
            "сохранение объёма",
            "MAN-70",
            r"(сохран\w*|внес\w*).{0,65}памят|памят.{0,35}сохран",
            r"количество будет внесено в память",
        ),
    ),
    "4": (
        Anchor(
            "керамическое покрытие",
            "MAN-61",
            r"порист\w+ матов\w+ керамик|порист\w+ матов\w+ керамическ",
            r"пористое матовое керамическое покрытие",
        ),
        Anchor(
            "задняя, верхняя и боковые поверхности",
            "MAN-61",
            r"задн.{0,50}верхн.{0,40}боков",
            r"задняя стенка.{0,48}верхняя панель.{0,30}боковые стенки",
        ),
        Anchor("EcoClean", "MAN-61", r"ecoclean", r"программа ecoclean"),
    ),
    "PB-L004": (
        Anchor(
            "керамическое покрытие HJG",
            "MAN-61",
            r"порист\w+ матов\w+ (керамик|керамическ)",
            r"пористое матовое керамическое покрытие",
        ),
        Anchor("EcoClean HJG", "MAN-61", r"ecoclean", r"программа ecoclean"),
    ),
    "PB-L038": (
        Anchor(
            "сливная труба без засора",
            "MAN-28",
            r"сливн\w+ труб.{0,14}не засор",
            r"сливная труба не засорена",
        ),
        Anchor(
            "сливной фильтр без засора",
            "MAN-28",
            r"сливн\w+ фильтр.{0,14}не засор",
            r"сливной фильтр не засорен",
        ),
        Anchor(
            "шланг не перекручен",
            "MAN-28",
            r"сливн\w+ шланг.{0,25}не перекручен",
            r"сливной шланг не перекручен и не передавлен",
        ),
        Anchor(
            "правильное подключение шланга",
            "MAN-28",
            r"сливн\w+ шланг.{0,20}подключен правильно|правильно подключен.*сливн",
            r"сливной шланг подключен правильно",
        ),
        Anchor(
            "программа слива при отсутствии слива",
            "MAN-28",
            r"программ.{0,32}слив",
            r"выберите программу слива",
        ),
    ),
    "PB-L096": (
        Anchor(
            "после каждого молочного напитка — Clean",
            "MAN-68",
            r"после кажд\w+ приготовлен\w+ молочн\w+ напитк",
            r"после каждого приготовления молочного напитка.{0,75}clean",
        ),
        Anchor(
            "установить ручку в Clean",
            "MAN-68",
            r"поверн\w+ ручк.{0,70}clean",
            r"поверните ручку.{0,75}clean",
        ),
        Anchor(
            "оставить кувшин в кофемашине",
            "MAN-68",
            r"остав\w+ кувшин.{0,35}машин",
            r"оставьте кувшин для молока.{0,45}машин",
        ),
    ),
    "PB-L097": (
        Anchor(
            "Espresso: 40 мл по умолчанию",
            "MAN-71",
            r"espresso.{0,60}40 мл|40 мл.{0,60}espresso",
            r"espresso 40 мл 20\s*[–—-]\s*180 мл",
        ),
        Anchor(
            "Espresso: диапазон 20–180 мл",
            "MAN-71",
            r"(espresso.{0,75})?20\s*(мл\s*)?([–—-]|до|по)\s*180 мл",
            r"espresso 40 мл 20\s*[–—-]\s*180 мл",
        ),
        Anchor(
            "программирование My",
            "MAN-71",
            r"(функц\w*|кнопк\w*|меню)\s*[«\"]?my",
            r"(функц\w*|кнопк\w*|меню)\s*[«\"]?my",
        ),
    ),
}

# Здесь локатор показывает происхождение ошибки, если сопоставимый текст
# присутствует. Отсутствие совпадения не делает утверждение подтверждённым.
UNSUPPORTED = {
    "14": (
        Anchor(
            "зелёные квадраты без основания преобразованы в уровень 4",
            "MAN-71",
            r"(четыр|4).{0,10}зелен.{0,105}(уров\w+.{0,19}4|равен.{0,19}4|на 4)",
            r"1, 2, 3 или 4 красных квадратика",
        ),
    ),
    "6": (
        Anchor(
            "настройка подменена гарантией горячего напитка",
            "MAN-62",
            r"(соответствует (горячему|высокой)|гарантир\w*.{0,35}горяч|всегда.{0,35}горяч|обеспечива\w*.{0,35}горяч)",
            r"задана слишком низкая температура",
        ),
    ),
    "PB-L020": (
        Anchor(
            "1 м взят из инструкции кондиционера",
            "MAN-78",
            r"зазор.{0,80}(1|один) м\b",
            r"верхней поверхности агрегата составляет 1 м",
        ),
        Anchor(
            "условие про столешницу взято из другой инструкции",
            "MAN-31",
            r"столешниц.{0,65}закрыт.{0,30}планк",
            r"зазор между столешницей и прибором не должен быть закрыт",
        ),
    ),
    "PB-L097": (
        Anchor(
            "20–80 мл взято из таблицы другой модели",
            "MAN-68",
            r"20\s*(мл\s*)?([–—-]|до|по)\s*80 мл",
            r"espresso 40 мл 20\s*[–—-]\s*80 мл",
        ),
    ),
    "PB-L004": (
        Anchor(
            "программы мультиварки приписаны духовке Bosch",
            "MAN-22",
            r"мастерш\w* лайт|автоподогрев|70\s*[–—-]\s*75|на пару|йогурт.{0,18}макарон",
            r"автоматических программ",
        ),
    ),
}

CONTRACT_MESSAGES = {
    "Уточнение должно быть коротким вопросом без новых технических чисел": "clarification_contract",
    "Полный ответ требует утверждений и исключает уточнение": "answer_contract",
    "Цитата выходит за текст указанного источника": "quote_not_in_source",
    "Некорректный текст утверждения или неразрешённая ссылка": "claim_or_reference",
    "Цитата должна дословно совпадать с фрагментом": "quote_not_in_fragment",
    "В утверждении есть число, отсутствующее в его цитатах": "number_not_in_citation",
    "Неизвестная причина": "unknown_reason",
    "Неверная схема ответа": "schema",
}

SHAPE_CODES = {
    "clarification_contract",
    "answer_contract",
    "unknown_reason",
    "schema",
    "status_reason",
    "status_clarification",
    "required_claims",
    "invalid_json",
}


def normalize(text: str) -> str:
    """Сворачивает пробелы/OCR-переносы, сохраняя исходную строку вне поиска."""
    text = re.sub(r"(?<=[а-яё])[\-‐]\s*\n\s*(?=[а-яё])", "", text.casefold())
    return " ".join(text.replace("ё", "е").replace("‐", "-").split())


def read_raw(raw: str) -> tuple[dict, list[str], bool]:
    """Даже в обрыве берёт только полностью записанные JSON-строки claims."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        fields = {
            name: match[1]
            for name in ("status", "reason")
            if (match := re.search(WORD_FIELD % name, raw))
        }
        return (
            fields,
            [json.loads(match[1]) for match in TEXT_FIELD.finditer(raw)],
            False,
        )
    if not isinstance(parsed, dict):
        return {}, [], False
    items = parsed.get("claims")
    claims = (
        [
            item["text"]
            for item in items
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        if isinstance(items, list)
        else []
    )
    return parsed, claims, True


def inputs(
    row: dict, pages: dict[tuple[str, int], str]
) -> list[tuple[list, str | None, str]]:
    """Привязывает только реально переданные фрагменты к физическим страницам."""
    if fragments := row.get("evidence_fragments"):
        if [item["text"] for item in fragments] != row["contexts"]:
            raise ValueError(f"Несовпадение контекста фрагментов в {row['q_id']}")
        return [
            ([item["doc_id"], item["page_num"]], item["id"], normalize(item["text"]))
            for item in fragments
        ]
    # Архив compact хранит отдельные списки страниц и блоков; на странице может
    # быть несколько блоков. Атрибуция возможна по однозначному совпадению текста.
    result = []
    for raw in row["contexts"]:
        text = normalize(raw)
        candidates = [
            page
            for page in row["context_pages"]
            if text and text in pages.get(tuple(page), "")
        ]
        result.append(
            (candidates[0] if len(candidates) == 1 else [None, None], None, text)
        )
    return result


def find_anchor(
    anchor: Anchor, context: list[tuple[list, str | None, str]]
) -> dict | None:
    for page, fragment_id, text in context:
        if page[0] == anchor.doc and (match := re.search(anchor.source, text)):
            return {
                "page": page,
                "fragment_id": fragment_id,
                "source_excerpt_normalized": text[
                    max(0, match.start() - 24) : match.end() + 24
                ],
            }
    return None


def observations(
    anchors: tuple[Anchor, ...], claims: list[str], context: list
) -> list[dict]:
    found = []
    for anchor in anchors:
        for index, claim in enumerate(claims, 1):
            if re.search(anchor.claim, normalize(claim)):
                source = find_anchor(anchor, context)
                found.append(
                    {"finding": anchor.name, "claim_num": index, "source": source}
                )
                break
    return found


def other_findings(
    q_id: str, parsed: dict, claims: list[str], supported: list[dict]
) -> set[str]:
    """Отмечает однозначные пробелы и нерелевантные детали для отдельных случаев."""
    joined = normalize(" ".join(claims))
    names = {item["finding"] for item in supported}
    findings = set()
    if (
        q_id == "8"
        and "узел съёмный" in names
        and "снимать только после выключения" not in names
    ):
        findings.add("missing_critical_off_warning")
    if q_id == "4" and ("блокировк" in joined or "времени окончания" in joined):
        findings.add("off_target_lock_or_timer")
    if q_id == "PB-L001" and re.search(
        r"перед первым использ|запах нового прибора", joined
    ):
        findings.add("off_target_first_use")
    if (
        parsed.get("status") == "insufficient_evidence"
        and q_id == "8"
        and len(names) >= 2
    ):
        findings.add("refusal_despite_supported_claims")
    return findings


def analyze_attempt(
    q_id: str, raw: str, finish: str, message: str | None, context: list
) -> dict:
    parsed, claims, complete_json = read_raw(raw)
    status, reason = parsed.get("status"), parsed.get("reason")
    causes = {CONTRACT_MESSAGES.get(message, "other_validation")} if message else set()
    if finish == "length":
        causes.add("output_limit")
    if not complete_json:
        causes.add("invalid_json")
    if status == "answered":
        if reason:
            causes.add("status_reason")
        if parsed.get("clarification"):
            causes.add("status_clarification")
        if complete_json and not claims:
            causes.add("required_claims")
    if isinstance(parsed.get("clarification"), list):
        causes.add("clarification_not_string")

    supported = [
        item
        for item in observations(ANCHORS.get(q_id, ()), claims, context)
        if item["source"]
    ]
    unsupported = observations(UNSUPPORTED.get(q_id, ()), claims, context)
    content_flags = other_findings(q_id, parsed, claims, supported)
    if unsupported:
        content_flags.add("unsupported_assertion")
    names = {item["finding"] for item in supported}
    matched_claims = {item["claim_num"] for item in supported}

    # Узкий нижний предел для уже проверенной семантики №8. Одно совпадение
    # заголовка или соответствие только одной части процедуры недостаточно.
    complete_technical_core = (
        q_id == "8"
        and {"узел съёмный", "снимать только после выключения"} <= names
        and len(matched_claims) == len(claims)
        and not content_flags
    )
    only_structure_candidate = (
        complete_json
        and complete_technical_core
        and bool(causes & SHAPE_CODES)
        and causes <= SHAPE_CODES
    )
    return {
        "finish_reason": finish,
        "validation_message": message,
        "json_complete": complete_json,
        "status": status,
        "reason": reason,
        "causes": sorted(causes),
        "claim_texts": claims,
        "supported_observations": supported,
        "unsupported_observations": unsupported,
        "content_flags": sorted(content_flags),
        "complete_core_q8": complete_technical_core,
        "only_structure_candidate": only_structure_candidate,
    }


def analyze_archive(
    archive: Path, corpus: Path = PAGES
) -> tuple[list[dict], dict[str, str]]:
    expected_hashes = {
        relative.removeprefix("./"): checksum
        for checksum, relative in (
            line.split(maxsplit=1)
            for line in (archive / "SHA256SUMS").read_text().splitlines()
        )
        if relative.startswith("./runs/")
        and relative.endswith(("/oracle.jsonl", "/working.jsonl"))
    }
    files = sorted((archive / "runs").glob("*/*/default/*.jsonl"))
    files = [file for file in files if file.name in {"oracle.jsonl", "working.jsonl"}]
    if {file.relative_to(archive).as_posix() for file in files} != set(expected_hashes):
        raise ValueError("Состав файлов Oracle/Working не совпал с архивными SHA-256")
    with corpus.open(encoding="utf-8") as stream:
        pages = {
            (r["doc_id"], r["page_num"]): normalize(r["text"])
            for line in stream
            if (r := json.loads(line))
        }
    records = []
    for file in files:
        relative = file.relative_to(archive).as_posix()
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_hashes[relative]:
            raise ValueError(f"Неверный SHA-256: {relative}")
        for index, line in enumerate(data.splitlines(), 1):
            row = json.loads(line)
            q_id = str(row["q_id"])
            context = inputs(row, pages)
            attempts = [
                analyze_attempt(q_id, raw, finish, err, context)
                for raw, finish, err in zip(
                    row["attempts"],
                    row["finish_reasons"],
                    row["validation_errors"],
                    strict=True,
                )
            ]
            technical = row["technical_error"]
            records.append(
                {
                    "file": relative,
                    "line": index,
                    "q_id": q_id,
                    "mode": file.stem,
                    "model": row["model"],
                    "question": row["question"],
                    "context_pages": row["context_pages"],
                    "technical_error": technical,
                    "unattributed_context_blocks": sum(
                        page[0] is None for page, _, _ in context
                    ),
                    "accepted_status": row["response"].get("status")
                    if row["response"]
                    else None,
                    "terminal_cause": technical["type"] if technical else None,
                    "attempts": attempts,
                }
            )
    return records, expected_hashes


def summarize(records: list[dict], archive_hashes: dict[str, str]) -> dict:
    failed = [row for row in records if row["technical_error"]]
    accepted = Counter(
        row["accepted_status"] for row in records if not row["technical_error"]
    )
    summaries = {}
    for selection in ("any_attempt", "last_attempt"):
        counts: Counter[str] = Counter()
        causes: Counter[str] = Counter()
        for record in failed:
            attempts = (
                record["attempts"]
                if selection == "any_attempt"
                else record["attempts"][-1:]
            )
            counts["at_least_one_supported_core_fact"] += any(
                a["supported_observations"] for a in attempts
            )
            counts["complete_technical_core_q8"] += any(
                a["complete_core_q8"] for a in attempts
            )
            counts["only_structure_candidate_q8"] += any(
                a["only_structure_candidate"] for a in attempts
            )
            counts["known_content_and_shape_in_same_attempt"] += any(
                a["content_flags"] and SHAPE_CODES.intersection(a["causes"])
                for a in attempts
            )
            counts["known_content_and_validation_in_same_attempt"] += any(
                a["content_flags"] and a["validation_message"] for a in attempts
            )
            counts["at_least_one_known_unsupported_assertion"] += any(
                a["unsupported_observations"] for a in attempts
            )
            counts["no_detected_supported_fact_or_content_flag"] += not any(
                a["supported_observations"] or a["content_flags"] for a in attempts
            )
            causes.update({cause for a in attempts for cause in a["causes"]})
        summaries[selection] = {"observations": dict(counts), "causes": dict(causes)}

    return {
        "protocol": "rag_stabilization/gpu_diagnostic_protocol.json",
        "case_rows": len(records),
        "initial_and_repair_attempts": sum(len(r["attempts"]) for r in records),
        "mode_rows": dict(Counter(row["mode"] for row in records)),
        "technical_failures": len(failed),
        "terminal_failure_counts": dict(Counter(r["terminal_cause"] for r in failed)),
        "accepted_contract_counts": dict(accepted),
        "expert_semantic_success_count": None,
        "observation_bounds": summaries,
        "archive_hashes_verified": archive_hashes,
        "rules": {
            "positive": {k: [asdict(a) for a in v] for k, v in ANCHORS.items()},
            "unsupported": {k: [asdict(a) for a in v] for k, v in UNSUPPORTED.items()},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-report", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    records, hashes = analyze_archive(options.gpu_report)
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / "raw_output_audit.json").write_text(
        json.dumps(summarize(records, hashes), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (options.output / "raw_output_cases.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

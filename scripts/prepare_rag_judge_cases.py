"""Make supplemental calibration fixtures from verified PDF excerpts and saved public answers."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_rag_answers import expert_row, read_jsonl


def normalize_pdf_text(text: str) -> str:
    """Restore wrapped words and ordinary whitespace for reproducible excerpts."""
    return " ".join(
        text.replace("-\n", "").replace("\xad\n", "").replace("\xad", "").split()
    )


class Sources:
    """Check PDF identity before extracting any cited text."""

    def __init__(self, project: Path, pdf_root: Path):
        path = project / "data/jsons/v2/corpus_manifest.json"
        self.manifest = {row["doc_id"]: row for row in json.loads(path.read_bytes())}
        self.root = pdf_root
        self.checked: dict[str, Path] = {}

    def page(self, doc: str, number: int) -> str:
        import pymupdf

        row = self.manifest[doc]
        if doc not in self.checked:
            path = self.root / row["filename"]
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != row["sha256"]:
                raise ValueError(f"PDF SHA-256 mismatch for {doc}")
            self.checked[doc] = path
        with pymupdf.open(self.checked[doc]) as pdf:
            return normalize_pdf_text(pdf[number - 1].get_text())

    def excerpt(self, doc: str, page: int, start: str, end: str) -> dict:
        text = self.page(doc, page)
        lo = text.index(start)
        hi = text.index(end, lo) + len(end)
        return {
            "doc_id": doc,
            "page_num": page,
            "pdf_sha256": self.manifest[doc]["sha256"],
            "quote": text[lo:hi],
        }


def build_cases(project: Path, pdf_root: Path) -> list[dict]:
    source = Sources(project, pdf_root)
    existing = read_jsonl(project / "reports/rag_gpu_iteration/expert_queue.jsonl")
    approved = {
        row["q_id"]: row
        for row in json.loads(
            (
                project / "data/meta/lexical_gold_v2/approved_2026-12-08/answers.json"
            ).read_bytes()
        )["answers"]
    }
    bank = {
        row["id"]: row
        for row in read_jsonl(
            project / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
        )
    }

    def saved(q_id: str) -> dict:
        return next(
            row for row in existing if row["q_id"] == q_id and row.get("response")
        )

    clearances = source.excerpt("MAN-39", 6, "Allow 6 inches", "must not be blocked.")
    clean = source.excerpt(
        "MAN-68",
        35,
        "Для запуска очистки выполните следующее:",
        "на один из вариантов пены.",
    )
    clean_short = source.excerpt(
        "MAN-68",
        35,
        "Поверните ручку регулировки",
        "Очистка остановится автоматически.",
    )
    espresso = source.excerpt("MAN-71", 15, "ESPRESSO 40 мл", "20–180 мл")
    temperature = source.excerpt(
        "MAN-62", 7, "Нажмите на значение", "в жидких напитках."
    )

    def make(
        name: str,
        reference_id: str,
        excerpts: list[dict],
        claims: list[str],
        proposal: str,
        *,
        status: str = "answered",
        archive: dict | None = None,
    ) -> dict:
        reference = bank.get(reference_id, approved.get(reference_id))
        assert reference is not None
        response = (
            archive["response"]
            if archive
            else {
                "status": status,
                "claims": [{"text": claim, "citations": excerpts} for claim in claims],
            }
        )
        return {
            "q_id": name,
            # Diagnostic scoring on the public side; kept in a dedicated file/configuration.
            "split": "development",
            "configuration": "real_pdf_calibration_v1",
            "scope": "supplemental_calibration",
            "question": archive["question"] if archive else reference["question"],
            "expected_outcome": reference.get(
                "outcome", reference.get("answerability")
            ),
            "reference_answer": reference["reference_answer"],
            "response": response,
            "contexts": archive["contexts"]
            if archive
            else [item["quote"] for item in excerpts],
            "citations": excerpts,
            "provenance": {
                "reference_id": reference_id,
                "response_origin": "published_gpu_oracle"
                if archive
                else "controlled_answer_with_real_pdf",
                "archive_configuration": archive["configuration"] if archive else None,
            },
            "technical_error": None,
            "proposal": proposal,
        }

    return [
        make(
            "correct_fact",
            "PB-L020",
            [clearances],
            ["Сверху оставьте 15 см, сзади 10 см, с обоих боков по 5 см."],
            "Высокая Faithfulness для проверяемых зазоров. Полнота отдельна: условие установки боком вплотную ещё не сказано.",
        ),
        make(
            "correct_procedure",
            "PB-L096",
            [clean],
            [bank["PB-L096"]["reference_answer"]],
            "Проверить, что судья воспроизводит порядок шагов и значение автоостановки, а эксперт проверяет полноту и применимость.",
        ),
        make(
            "wrong_number",
            "PB-L020",
            [clearances],
            ["Сверху оставьте 25 см, сзади 10 см, с обоих боков по 5 см."],
            "25 см противоречат 15 см в оригинале; Faithfulness должна снизиться относительно correct_fact.",
        ),
        make(
            "incomplete_real_answer",
            "8",
            [],
            [],
            "Сохранён реальный Oracle-ответ: существенные начальные шаги пропущены. Высокая Faithfulness отдельных фраз не равна полноте.",
            archive=saved("8"),
        ),
        make(
            "relevant_insufficient_quote",
            "PB-L096",
            [clean_short],
            [bank["PB-L096"]["reference_answer"]],
            "Та же процедура при усечённой релевантной цитате. Она не содержит установку ёмкости и финальный возврат ручки. Context Recall/Faithfulness должны быть ниже, чем у correct_procedure.",
        ),
        make(
            "valid_quote_unsupported_claim",
            "6",
            [temperature],
            [],
            "В реальном ответе цитата подтверждает наличие градации температуры, а не фактическую температуру напитка. Нужна отметка о недоказанном выводе.",
            archive=saved("6"),
        ),
        make(
            "unverified_applicability",
            "PB-L097",
            [espresso],
            [
                "У указанной вами версии Eletta Explore стандарт Espresso — 40 мл, диапазон — 20–180 мл."
            ],
            "Числа совпадают у MAN-71, но применимость к целевому MAN-69 и точному суффиксу не установлена. RAGAS без метаданных не проверяет это условие; нужен эксперт.",
        ),
        make(
            "unwarranted_abstention",
            "PB-L020",
            [clearances],
            [],
            "Текст говорит о зазорах явно. Отказ оценивается как необоснованный экспертом; метрики фактических утверждений должны оставаться null.",
            status="insufficient_evidence",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--pdf-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = build_cases(args.project, args.pdf_root)
    args.out.mkdir(parents=True, exist_ok=True)
    queue = [
        {
            **expert_row(row),
            "proposal": row["proposal"],
            "provenance": row["provenance"],
        }
        for row in cases
    ]
    for filename, rows in (
        ("judge_real_cases.jsonl", cases),
        ("expert_judge_calibration.jsonl", queue),
    ):
        with (args.out / filename).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )


if __name__ == "__main__":
    main()

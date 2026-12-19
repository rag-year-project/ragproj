"""Терминальное представление проверенного ответа и диагностического отчёта."""

import json
import re

_UNSAFE_TERMINAL = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]"
)
_MODES = {
    "generative": "генерация",
    "partial_recovery": "восстановление частичного ответа",
    "extractive": "дословное извлечение",
}


def _sources(response):
    seen = set()
    for claim in response.get("claims", ()):
        for citation in claim["citations"]:
            source = citation["source"]
            page = source["hit"]["doc_id"], source["hit"]["page_num"]
            if page not in seen:
                seen.add(page)
                yield page, source


def _verbose(row: dict, response: dict) -> list[str]:
    query = row["query"]
    params = ", ".join(
        f"{key}={query[key] or '—'}" for key in ("brand", "category", "model")
    )
    lines = [f"\nQuery — {params}"]
    hits = row.get("hits", ())
    docs = row.get("manual_ids", ())
    lines.append(f"Retrieval — {row['retriever']}, документы {', '.join(docs) or '—'}")
    if row.get("routing_clarification"):
        lines.append(f"  {row['routing_clarification']}")
    pages: dict[tuple[str, int], float] = {}
    for hit in hits:
        pages.setdefault((hit["doc_id"], hit["page_num"]), hit["score"])
    for rank, ((doc, page), score) in enumerate(pages.items(), 1):
        lines.append(f"  {rank}. {doc}, стр. {page} · score={score:.4g}")

    unit = "приближение в UTF-8 байтах" if row.get("context_is_estimate") else "токенов"
    lines.append(
        f"Context Builder — {row['strategy']}, {row.get('context_tokens', '—')} / "
        f"{row.get('context_budget', '—')} {unit} с обёрткой промпта"
    )
    fragments = row.get("evidence_fragments", row.get("context_chunks", ()))
    for source in fragments:
        span = source.get("page_span") or (source["start_char"], source["end_char"])
        label = f" [{span[0]}:{span[1]}]" if span[0] is not None else ""
        snippet = " ".join(source["text"].split())[:140]
        lines.append(
            f"  {source['id']} · {source['doc_id']}, стр. {source['page_num']}{label} · {snippet}"
        )
    if row.get("shown_contexts") is not None:
        lines.append("  Переданные модели кандидаты дословного извлечения:")
        lines.extend(f"    {snippet}" for snippet in row["shown_contexts"])

    lines.append(
        f"LLM — {row['model']}, {row['prompt']}, {row['decoding']} · "
        f"вход {row.get('prompt_tokens')}, выход {row.get('completion_tokens')}"
    )
    for n, prompt in enumerate(row.get("attempt_prompts", ()), 1):
        lines.append(f"  Промпт {n} — {json.dumps(prompt, ensure_ascii=False)}")
    for n, raw in enumerate(row.get("attempts", ()), 1):
        lines.append(f"  Сырой ответ {n} — {raw}")

    lines.append(f"Validation — принятых утверждений {len(response.get('claims', ()))}")
    for n, error in enumerate(row.get("validation_errors", ()), 1):
        if error:
            lines.append(f"  Отклонение попытки {n} — {error}")
    if row.get("recovery"):
        lines.append(
            f"  Восстановление — {json.dumps(row['recovery'], ensure_ascii=False)}"
        )
    lines.append("Citation Resolution")
    for claim in response.get("claims", ()):
        for citation in claim["citations"]:
            hit = citation["source"]["hit"]
            lines.append(
                f"  {citation['id']} → {hit['doc_id']}, стр. {hit['page_num']} · {citation['quote']}"
            )
    if row.get("timings_ms"):
        stages = ", ".join(
            f"{stage} {value:.0f} мс" for stage, value in row["timings_ms"].items()
        )
        lines.append(f"Время по этапам — {stages}")
    return lines


def format_result(row: dict, *, verbose: bool = False) -> str:
    """Показать вопрос, решение, ограничения и источники без оформления LLM."""
    lines = [f"Вопрос — {row['question']}"]
    response = row["response"] or {}
    if row["technical_error"]:
        error = row["technical_error"]
        lines.append(f"Техническая ошибка ({error['type']}) — {error['message']}")
    else:
        mode = row.get("answer_mode")
        label = f" · {_MODES.get(mode, mode)}" if mode else ""
        lines.extend((f"Статус — {response['status']}{label}", response["answer"]))
        if response.get("reason"):
            lines.append(f"Причина — {response['reason']}")
        for (doc, page), source in _sources(response):
            link = source.get("pdf_url") or source.get("pdf_filename") or ""
            model = source.get("model") or ""
            lines.append(
                f"  {doc}, физ. стр. {page}"
                + (f" · {model}" if model else "")
                + (f" · {link}" if link else "")
            )
    limits = row.get("context_limits", ())
    if limits:
        lines.append(f"Ограничения — {', '.join(limits)}")
    total = row.get("timings_ms", {}).get("total")
    if total is not None:
        lines.append(f"Время — {total:.0f} мс")
    if verbose:
        lines.extend(_verbose(row, response))
    return _UNSAFE_TERMINAL.sub("", "\n".join(lines))

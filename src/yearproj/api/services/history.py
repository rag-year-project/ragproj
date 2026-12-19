"""Сохранение вызовов RAG и статистика по сохранённой истории."""

from datetime import UTC, datetime
from math import ceil
from statistics import mean

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from yearproj.api.db.models import Prediction
from yearproj.api.schemas import (
    ForwardRequest,
    ForwardResponse,
    HistoryEntry,
    HistoryResponse,
    LatencyQuantiles,
    StatsResponse,
)


def record_call(
    session: Session,
    payload: ForwardRequest,
    duration_ms: float,
    *,
    status_code: int = 200,
    response: ForwardResponse | None = None,
    error_detail: str | None = None,
) -> None:
    session.add(
        Prediction(
            created_at=datetime.now(UTC),
            question=payload.question,
            brand=payload.brand,
            category=payload.category,
            model=payload.model,
            status_code=status_code,
            duration_ms=duration_ms,
            response_json=response.model_dump_json() if response is not None else None,
            error_detail=error_detail,
        )
    )
    session.commit()


def _to_entry(row: Prediction) -> HistoryEntry:
    created_at = row.created_at
    if created_at.tzinfo is None:  # SQLite возвращает UTC без информации о зоне.
        created_at = created_at.replace(tzinfo=UTC)
    return HistoryEntry(
        id=row.id,
        created_at=created_at.astimezone(UTC),
        request=ForwardRequest(
            question=row.question,
            brand=row.brand,
            category=row.category,
            model=row.model,
        ),
        status_code=row.status_code,
        duration_ms=row.duration_ms,
        response=(
            ForwardResponse.model_validate_json(row.response_json)
            if row.response_json is not None
            else None
        ),
        error_detail=row.error_detail,
    )


def list_history(
    session: Session,
    *,
    limit: int,
    offset: int,
    brand: str | None = None,
    status_code: int | None = None,
) -> HistoryResponse:
    query = select(Prediction)
    if brand is not None:
        query = query.where(func.lower(Prediction.brand) == brand.lower())
    if status_code is not None:
        query = query.where(Prediction.status_code == status_code)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(
        query.order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return HistoryResponse(
        items=[_to_entry(row) for row in rows], total=total, limit=limit, offset=offset
    )


def statistics(session: Session) -> StatsResponse:
    rows = session.execute(
        select(Prediction.duration_ms, Prediction.status_code).order_by(
            Prediction.duration_ms
        )
    ).all()
    durations = [duration for duration, _ in rows]
    total = len(durations)
    successful = sum(200 <= code < 300 for _, code in rows)

    def percentile(q: float) -> float | None:
        # Nearest rank: для одной записи все квантили равны её длительности.
        return durations[ceil(q * total) - 1] if total else None

    return StatsResponse(
        total_calls=total,
        successful_calls=successful,
        failed_calls=total - successful,
        duration_ms=LatencyQuantiles(
            mean=mean(durations) if total else None,
            p50=percentile(0.50),
            p95=percentile(0.95),
            p99=percentile(0.99),
        ),
    )


def clear_history(session: Session) -> int:
    result = session.connection().execute(delete(Prediction))
    count = result.rowcount
    session.commit()
    return count

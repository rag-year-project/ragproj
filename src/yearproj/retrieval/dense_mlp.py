"""Учебная проверка MLP на замороженных векторах; вне рабочего ретривера."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from yearproj.evaluation.evaluation_pipeline import PageJudgment
from yearproj.evaluation.retrieval_metrics import PageKey


def pair_features(queries: Mapping[str, NDArray], pages: Mapping[PageKey, NDArray],
                  labels: Sequence[tuple[str, PageJudgment]]) -> tuple[NDArray, NDArray]:
    """Подготовить явные положительные (2–3) и отрицательные (0) учебные пары.

    Вызывающий передаёт отдельно выделенную обучающую разметку. Неизвестные,
    предварительные и вспомогательные пары не используются.
    """
    values, targets = [], []
    for qid, judgment in labels:
        if judgment.status != "confirmed" or judgment.grade not in {0, 2, 3}:
            continue
        query = np.asarray(queries[qid], dtype=np.float32)
        page = np.asarray(pages[judgment.key], dtype=np.float32)
        if (query.ndim != 1 or query.size == 0 or query.shape != page.shape
                or not np.isfinite(query).all() or not np.isfinite(page).all()):
            raise ValueError("Несовместимые векторы учебной пары")
        values.append(np.concatenate((query, page)))
        targets.append(float(judgment.grade >= 2))
    if set(targets) != {0.0, 1.0}:
        raise ValueError("Для обучения нужны явно размеченные примеры обоих классов")
    return np.stack(values), np.asarray(targets, dtype=np.float32)


def smoke_train() -> tuple[float, float]:
    """Проверить несколько шагов BCE на синтетических замороженных векторах."""
    import torch
    from torch import nn

    queries = {"demo": np.array([0.5, 0.5], dtype=np.float32)}
    pages = {("MAN-1", 1): np.array([1.0, 0.0]), ("MAN-1", 2): np.array([0.0, 1.0])}
    labels = [("demo", PageJudgment(key, grade, "confirmed"))
              for key, grade in zip(pages, (3, 0), strict=True)]
    x_data, y_data = pair_features(queries, pages, labels)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        mlp = nn.Sequential(nn.Linear(x_data.shape[1], 8), nn.ReLU(), nn.Linear(8, 1))
        x, target = torch.from_numpy(x_data), torch.from_numpy(y_data)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.SGD(mlp.parameters(), lr=0.3)
        initial = float(criterion(mlp(x).squeeze(-1), target).detach())
        for _ in range(10):
            optimizer.zero_grad()
            loss = criterion(mlp(x).squeeze(-1), target)
            loss.backward()
            optimizer.step()
        final = float(criterion(mlp(x).squeeze(-1), target).detach())
    return initial, final


if __name__ == "__main__":
    before, after = smoke_train()
    print(f"Синтетические пары, BCE: {before:.6f} → {after:.6f}")

"""Построить сводку по измерениям JSONL и при необходимости сохранить график."""

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from yearproj.evaluation.rag_study_design import CurvePoint, CurveRun, summarize_curve


def plot_curve(points: Sequence[CurvePoint], output: Path) -> None:
    """Разнести метрики и оси размера, сохраняя пропуски и неопределённость."""
    import matplotlib.pyplot as plt

    panels = defaultdict(lambda: defaultdict(list))
    for point in points:
        panels[point.evaluation_set, point.metric, point.size_axis][
            point.configuration
        ].append(point)
    if not panels:
        raise ValueError("Для графика требуется хотя бы одна измеренная точка")
    figure, axes = plt.subplots(
        len(panels), 1, squeeze=False, figsize=(8, 3.5 * len(panels))
    )
    for (evaluation_set, metric, size_axis), axis in zip(
        sorted(panels), axes[:, 0], strict=True
    ):
        candidates = panels[evaluation_set, metric, size_axis]
        for configuration, series in sorted(candidates.items()):
            series.sort(key=lambda point: point.subset_size)
            (line,) = axis.plot(
                [p.subset_size for p in series],
                [p.mean if p.mean is not None else float("nan") for p in series],
                "o-",
                label=configuration,
            )
            for p in series:
                if p.sample_std is not None and p.mean is not None:
                    axis.errorbar(
                        p.subset_size,
                        p.mean,
                        yerr=p.sample_std,
                        fmt="none",
                        color=line.get_color(),
                    )
        axis.set(title=evaluation_set, xlabel=size_axis, ylabel=metric)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "measurements", type=Path, help="JSONL с фактическими измерениями"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Выходная JSON-сводка"
    )
    parser.add_argument("--plot", type=Path, help="График, например curve.png")
    args = parser.parse_args()

    try:
        with args.measurements.open(encoding="utf-8") as stream:
            runs = [CurveRun(**json.loads(line)) for line in stream if line.strip()]
        points = summarize_curve(runs)
        if args.plot is not None:
            plot_curve(points, args.plot)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.output.write_text(
        json.dumps([asdict(point) for point in points], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

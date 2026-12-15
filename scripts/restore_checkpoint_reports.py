"""Восстановить локально отчёты v0.3.0 для исследовательских ноутбуков."""

import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "6700e1760f314906f897ef7421344daa2811e1e8"


def main() -> None:
    try:
        archive = subprocess.check_output(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "archive",
                "--format=zip",
                CHECKPOINT,
                "reports",
            ],
            cwd=ROOT,
        )
    except subprocess.CalledProcessError:
        raise SystemExit(
            "Проверьте историю Git. Для загрузки выполните git fetch origin tag v0.3.0"
        ) from None

    restored = 0
    with ZipFile(BytesIO(archive)) as files:
        for item in files.infolist():
            if item.is_dir() or item.filename == "reports/lexical_v3/run.json":
                continue  # План поиска уже перенесён в configs/retrieval/.
            path = ROOT / item.filename
            if not path.resolve().is_relative_to(ROOT / "reports"):
                raise ValueError(f"Путь за пределами reports: {path}")
            if path.exists():
                continue
            data = files.read(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(data)
            restored += 1
    print(f"Восстановлено файлов в reports/: {restored}")


if __name__ == "__main__":
    main()

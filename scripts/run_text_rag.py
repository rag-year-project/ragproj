"""Совместимый запуск для существующих сценариев и команд GPU."""

from yearproj.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

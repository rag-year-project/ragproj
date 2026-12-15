"""Пути к ресурсам проекта и локальным результатам подготовки RAG."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "data/jsons"
LEXICAL_CONFIG = PROJECT_ROOT / "configs/retrieval/lexical_v3.json"
MVP_DATA = PROJECT_ROOT / ".tmp/rag-mvp"

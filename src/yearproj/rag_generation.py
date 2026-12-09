"""Генератор ответов через локальный llama.cpp и его фактический токенизатор."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from math import isfinite
from typing import Protocol
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Generation:
    """Сырой вывод модели и фактическое число токенов, когда оно доступно."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw_text: str | None = None
    shown_contexts: tuple[str, ...] | None = None


class Generator(Protocol):
    """Узкий интерфейс модели для пайплайна и тестовых реализаций."""

    model_id: str

    def generate(self, system: str, user: str, *, max_tokens: int) -> Generation:
        """Вернуть сырой структурированный вывод."""

    def count_messages(self, system: str, user: str) -> int | None:
        """Посчитать входные токены с шаблоном диалога при наличии метода."""


class GeneratorError(RuntimeError):
    """Техническая ошибка генератора, отдельная от содержательного отказа."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "generator_error",
        partial: Generation | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.partial = partial


class LlamaCppGenerator:
    """Адаптер штатного CPU-сервера llama.cpp без новых Python-зависимостей."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18081",
        model_id: str = "qwen2.5-0.5b-instruct-q4_k_m",
        *,
        schema: Mapping[str, object] | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        address = urlsplit(base_url)
        if (
            address.scheme != "http"
            or address.hostname not in {"127.0.0.1", "::1", "localhost"}
            or address.username is not None
            or address.password is not None
            or address.path not in {"", "/"}
            or address.query
            or address.fragment
        ):
            raise ValueError("Нужен HTTP-адрес локального сервера llama.cpp")
        if (
            not model_id.strip()
            or not isfinite(timeout)
            or timeout <= 0
            or not isfinite(temperature)
            or temperature < 0
            or type(seed) is not int
        ):
            raise ValueError("Неверная конфигурация генератора")
        self.model_id = model_id
        self._host = address.hostname
        self._port = address.port or 80
        self._timeout = timeout
        self._temperature = temperature
        self._seed = seed
        self._format = (
            {"type": "json_object"}
            if schema is None
            else {"type": "json_schema", "schema": dict(schema)}
        )

    def _payload(self, system: str, user: str) -> dict:
        return {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": self._format,
        }

    def _post(self, endpoint: str, payload: dict) -> tuple[int, dict | None]:
        connection = HTTPConnection(self._host, self._port, timeout=self._timeout)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        try:
            connection.request(
                "POST",
                endpoint,
                json.dumps(payload, ensure_ascii=False).encode(),
                headers,
            )
            with connection.getresponse() as response:
                status = response.status
                if status != 200:
                    return status, None
                raw = response.read(2 * 1024**2 + 1)
        except TimeoutError as exc:
            raise GeneratorError(
                "Истекло время запроса llama.cpp", kind="timeout"
            ) from exc
        except (OSError, HTTPException) as exc:
            raise GeneratorError(
                "Локальный сервер llama.cpp недоступен", kind="transport"
            ) from exc
        finally:
            connection.close()
        if len(raw) > 2 * 1024**2:
            raise GeneratorError(
                "Слишком большой ответ llama.cpp", kind="invalid_response"
            )
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GeneratorError(
                "Сервер вернул некорректный JSON", kind="invalid_response"
            ) from exc
        if not isinstance(body, dict):
            raise GeneratorError(
                "Сервер вернул некорректный ответ", kind="invalid_response"
            )
        return status, body

    def count_messages(self, system: str, user: str) -> int | None:
        """Учесть маркеры ролей и генерации из шаблона текущей модели."""
        status, reply = self._post(
            "/v1/chat/completions/input_tokens", self._payload(system, user)
        )
        if status in {404, 405, 501}:
            return None
        if reply is None:
            raise GeneratorError(f"Подсчёт токенов · HTTP {status}", kind="http")
        count = reply.get("input_tokens")
        if type(count) is not int or count < 0:
            raise GeneratorError(
                "Неверный счётчик входных токенов", kind="invalid_response"
            )
        return count

    def generate(self, system: str, user: str, *, max_tokens: int) -> Generation:
        """Запросить структурированный JSON и сохранить счётчики провайдера."""
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Нужен положительный резерв выходных токенов")
        payload = self._payload(system, user)
        payload.update(
            max_tokens=max_tokens,
            temperature=self._temperature,
            seed=self._seed,
            stream=False,
        )
        status, reply = self._post("/v1/chat/completions", payload)
        if reply is None:
            raise GeneratorError(f"Генерация · HTTP {status}", kind="http")
        try:
            (choice,) = reply["choices"]
            text = choice["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise GeneratorError(
                "Некорректный формат генерации", kind="invalid_response"
            ) from exc
        usage = reply.get("usage", {})
        if not isinstance(usage, dict):
            raise GeneratorError("Некорректный счётчик usage", kind="invalid_response")
        tokens = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in tokens
        ):
            raise GeneratorError(
                "Некорректные счётчики токенов", kind="invalid_response"
            )
        if choice.get("finish_reason") == "length":
            raise GeneratorError(
                "Модель исчерпала резерв генерации",
                kind="truncated",
                partial=Generation(text, *tokens) if isinstance(text, str) else None,
            )
        if (
            choice.get("finish_reason") != "stop"
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise GeneratorError("Модель не завершила ответ", kind="invalid_response")
        return Generation(text, *tokens)

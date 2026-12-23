"""Генератор ответов через локальный llama.cpp и его фактический токенизатор."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from math import isfinite
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

DecodingMode = Literal["free", "json", "static", "scoped", "tagged"]
_MAX_REPLY_BYTES = 2 * 1024**2


@dataclass(frozen=True)
class Generation:
    """Сырой вывод модели и фактическое число токенов, когда оно доступно."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw_text: str | None = None
    shown_contexts: tuple[str, ...] | None = None
    finish_reason: str | None = None


class Generator(Protocol):
    """Узкий интерфейс модели для пайплайна и тестовых реализаций."""

    @property
    def model_id(self) -> str: ...

    def generate(self, system: str, user: str, *, max_tokens: int) -> Generation:
        """Вернуть сырой структурированный вывод."""

    def count_messages(self, system: str, user: str) -> int | None:
        """Посчитать входные токены с шаблоном диалога при наличии метода."""


@runtime_checkable
class ScopedGenerator(Protocol):
    """Дополнительная возможность ограничить ссылки текущим контекстом."""

    def generate_scoped(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        citation_ids: tuple[str, ...],
    ) -> Generation:
        """Принять идентификаторы доказательств этого запроса."""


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
        decoding: DecodingMode | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        seed: int = 42,
        allow_docker_host: bool = False,
    ) -> None:
        address = urlsplit(base_url)
        allowed_hosts = {"127.0.0.1", "::1", "localhost"}
        if allow_docker_host:
            allowed_hosts.add("llama")  # Внутреннее имя сервиса Compose.
        if (
            address.scheme != "http"
            or address.hostname not in allowed_hosts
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
        self.decoding = (
            decoding
            if decoding is not None
            else ("static" if schema is not None else "json")
        )
        if self.decoding not in {"free", "json", "static", "scoped", "tagged"}:
            raise ValueError("Неизвестный режим декодирования")
        if self.decoding in {"static", "scoped", "tagged"} and schema is None:
            raise ValueError("Для ограниченного декодирования нужна JSON Schema")
        self._schema = deepcopy(dict(schema)) if schema is not None else None

    def _payload(self, system: str, user: str) -> dict:
        payload: dict[str, object] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.decoding == "json":
            payload["response_format"] = {"type": "json_object"}
        elif self.decoding in {"static", "scoped", "tagged"}:
            payload["response_format"] = {"type": "json_schema", "schema": self._schema}
        return payload

    def _scoped_schema(self, citation_ids: tuple[str, ...]) -> dict:
        """Изолировать список допустимых цитат в новой схеме одного запроса."""
        if (
            not isinstance(citation_ids, tuple)
            or any(
                not isinstance(item, str) or not item.strip() for item in citation_ids
            )
            or len(set(citation_ids)) != len(citation_ids)
        ):
            raise ValueError(
                "Идентификаторы доказательств должны быть уникальными строками"
            )
        # JSON Schema is a dynamic document supplied by the caller.
        schema: dict[str, Any] | None = deepcopy(self._schema)
        try:
            if schema is None:
                raise TypeError("Missing schema")
            properties = schema["properties"]
            claims = properties["claims"]
            citations = claims["items"]["properties"]["citations"]
            if citation_ids:
                identifier = {"type": "string", "enum": list(citation_ids)}
                if citations["items"].get("type") == "string":
                    citations["items"] = identifier
                else:
                    citations["items"]["properties"]["id"] = identifier
            else:
                claims["maxItems"] = 0
                status = properties["status"]
                status["enum"] = [
                    value
                    for value in status["enum"]
                    if value in {"needs_clarification", "insufficient_evidence"}
                ]
        except (KeyError, TypeError) as exc:
            raise ValueError("Схема не содержит структуру утверждений RAG") from exc
        return _tagged_schema(schema) if self.decoding == "tagged" else schema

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
                raw = response.read(_MAX_REPLY_BYTES + 1)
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
        if len(raw) > _MAX_REPLY_BYTES:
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
        """Запросить вывод в настроенном режиме и сохранить счётчики провайдера."""
        if self.decoding in {"scoped", "tagged"}:
            raise ValueError(
                "Для ограниченного контекста передайте идентификаторы текущих источников"
            )
        return self._generate(self._payload(system, user), max_tokens=max_tokens)

    def generate_scoped(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        citation_ids: tuple[str, ...],
    ) -> Generation:
        """В режиме scoped добавить к схеме enum из текущего контекста."""
        payload = self._payload(system, user)
        if self.decoding in {"scoped", "tagged"}:
            payload["response_format"]["schema"] = self._scoped_schema(citation_ids)
        return self._generate(payload, max_tokens=max_tokens)

    def _generate(self, payload: dict, *, max_tokens: int) -> Generation:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Нужен положительный резерв выходных токенов")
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
        reason = choice.get("finish_reason")
        partial = (
            Generation(
                text, *tokens, finish_reason=reason if isinstance(reason, str) else None
            )
            if isinstance(text, str)
            else None
        )
        if reason == "length":
            raise GeneratorError(
                "Модель исчерпала резерв генерации",
                kind="truncated",
                partial=partial,
            )
        if reason != "stop" or partial is None or not text.strip():
            raise GeneratorError(
                "Модель не завершила ответ", kind="invalid_response", partial=partial
            )
        return partial


def _tagged_schema(scoped: dict) -> dict:
    """Развернуть условные поля в совместимые с llama.cpp альтернативы oneOf."""
    original = scoped["properties"]
    disclosure = {"type": "string", "pattern": r"^[^?\r\n]{3,159}\?$"}
    options = []
    for status in original["status"]["enum"]:
        branch = deepcopy(scoped)
        props = branch["properties"]
        props["status"] = {"const": status}
        has_claims = status in {"answered", "partial"}
        if has_claims:
            props["claims"]["minItems"] = 1
        else:
            props["claims"]["maxItems"] = 0
        if status == "answered":
            props["reason"] = {"type": "null"}
        else:
            allowed = [
                reason for reason in original["reason"]["enum"] if reason is not None
            ]
            if "clarification" not in props and status == "needs_clarification":
                allowed = [reason for reason in allowed if reason != "outside_corpus"]
            props["reason"] = {"type": "string", "enum": allowed}
        if "clarification" in props:
            if status == "needs_clarification":
                props["clarification"] = disclosure
            elif status == "partial":
                props["clarification"] = {"anyOf": [{"type": "null"}, disclosure]}
            else:
                props["clarification"] = {"type": "null"}
        options.append(branch)
    return {"oneOf": options}

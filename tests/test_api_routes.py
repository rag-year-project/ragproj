"""API-контракт, настоящая цепочка RAG с управляемым генератором, JWT."""

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe
from uuid import UUID

import jwt
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from test_rag_pipeline import StubRetriever, fake_context

from yearproj.api.main import create_app
from yearproj.api.services.auth import ALGORITHM, AUDIENCE, ISSUER
from yearproj.api.services.rag import RagService
from yearproj.generation.rag_generation import Generation, GeneratorError
from yearproj.pipeline.rag_pipeline import PromptBudgetError, RAGPipeline

QUESTION = {
    "question": "Как нажимать клавишу?",
    "model": "A100",
    "brand": "ACME",
    "category": "печь",
}


class TestGenerator:
    """Управляемый ответ модели; цитаты создаёт и проверяет настоящий RAG."""

    __test__ = False
    model_id = "test-generator"

    def count_messages(self, system: str, user: str) -> int:
        return len((system + user).split())

    def generate(self, system: str, user: str, *, max_tokens: int) -> Generation:
        raise AssertionError("Для этого промпта ожидается scoped-генерация")

    def generate_scoped(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        citation_ids: tuple[str, ...],
    ) -> Generation:
        return Generation(
            json.dumps(
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "Удерживайте клавишу 4 секунды.",
                            "citations": [citation_ids[0]],
                        }
                    ],
                    "reason": None,
                }
            ),
            input_tokens=100,
            output_tokens=15,
        )


@pytest.fixture
def rag_service() -> RagService:
    pipeline = RAGPipeline(
        StubRetriever(),
        fake_context("Удерживайте клавишу 4 секунды."),
        TestGenerator(),
        prompt_version="fragments-minimal-v2",
        strategy="C3",
    )
    return RagService(pipeline=pipeline, generator_model=TestGenerator.model_id)


def test_forward_runs_real_pipeline_and_resolves_citation(
    rag_service: RagService,
) -> None:
    with TestClient(create_app(rag_service)) as client:
        response = client.post("/forward", json=QUESTION)

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "answered"
    assert "4 секунды" in data["answer"]
    assert data["generator_model"] == "test-generator"
    assert data["retriever"] == "bm25"
    citation = data["claims"][0]["citations"][0]
    assert citation["document_id"] == "MAN-1"
    assert citation["page_num"] == 1
    assert citation["pdf_url"] == "https://example.com/a.pdf"
    assert citation["quote"] == "Удерживайте клавишу 4 секунды."
    assert citation["page_span"] == [0, len(citation["quote"])]
    assert data["timings_ms"]["total"] >= 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": "  "},
        {"question": "x" * 2001},
        {"question": "Как включить?", "unexpected": True},
        {"question": 123},
    ],
)
def test_forward_validation(
    payload: dict[str, object], rag_service: RagService
) -> None:
    with TestClient(create_app(rag_service)) as client:
        response = client.post("/forward", json=payload)
    assert response.status_code == 422


def test_insufficient_evidence_is_not_http_failure() -> None:
    service = RagService(
        pipeline=RAGPipeline(
            StubRetriever(hits=()),
            fake_context(),
            TestGenerator(),
            prompt_version="fragments-minimal-v2",
        )
    )
    with TestClient(create_app(service)) as client:
        response = client.post("/forward", json=QUESTION)
        stats = client.get("/stats").json()
    assert response.status_code == 200
    assert stats["successful_calls"] == 1
    assert stats["answer_statuses"]["insufficient_evidence"] == 1
    assert stats["answer_statuses"]["answered"] == 0
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["claims"] == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (PromptBudgetError("too long"), 400),
        (GeneratorError("wrong response", kind="invalid_response"), 502),
        (GeneratorError("connection", kind="transport"), 503),
        (GeneratorError("timeout", kind="timeout"), 504),
    ],
)
def test_forward_translates_technical_errors(
    error: Exception,
    status: int,
    rag_service: RagService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_query: object) -> None:
        raise error

    monkeypatch.setattr(rag_service._get_pipeline(), "answer", fail)
    with TestClient(create_app(rag_service)) as client:
        response = client.post("/forward", json=QUESTION)
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)


def test_health_ready_and_models(
    rag_service: RagService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rag_service, "_generator_ready", lambda: True)
    with TestClient(create_app(rag_service)) as client:
        assert client.get("/health").json() == {
            "status": "ready",
            "corpus_ready": True,
            "generator_ready": True,
            "database_ready": True,
        }
        assert client.get("/health").status_code == 200
        models = client.get("/models").json()
        assert len(models) == 1
        assert models[0]["retriever"] == "bm25"
        assert client.get("/models/" + models[0]["id"]).json() == models[0]
        assert client.get("/models/unknown").status_code == 404


def test_missing_corpus_does_not_prevent_docs_and_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = RagService(corpus_dir=tmp_path / "missing")
    monkeypatch.setattr(service, "_generator_ready", lambda: False)
    with TestClient(create_app(service)) as client:
        assert client.get("/info").status_code == 200
        assert client.get("/docs").status_code == 200
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json() == {
            "status": "not_ready",
            "corpus_ready": False,
            "generator_ready": False,
            "database_ready": True,
        }
        assert client.post("/forward", json=QUESTION).status_code == 503


@pytest.fixture
def auth_secret(monkeypatch: pytest.MonkeyPatch) -> str:
    secret = token_urlsafe(48)
    monkeypatch.setenv("YEARPROJ_API_USERNAME", "tester")
    monkeypatch.setenv("YEARPROJ_API_JWT_SECRET", secret)
    monkeypatch.setenv(
        "YEARPROJ_API_PASSWORD_HASH", PasswordHash.recommended().hash("test-password")
    )
    return secret


def test_jwt_login_and_protected_route(
    rag_service: RagService, auth_secret: str
) -> None:
    with TestClient(create_app(rag_service)) as client:
        missing = client.get("/auth/me")
        assert missing.status_code == 401
        assert missing.headers["www-authenticate"] == "Bearer"
        assert (
            client.post(
                "/auth/token", data={"username": "tester", "password": "wrong"}
            ).status_code
            == 401
        )
        login = client.post(
            "/auth/token", data={"username": "tester", "password": "test-password"}
        )
        assert login.status_code == 200
        assert login.headers["cache-control"] == "no-store"
        assert login.json()["token_type"] == "bearer"
        token = login.json()["access_token"]
        claims = jwt.decode(
            token, auth_secret, algorithms=[ALGORITHM], issuer=ISSUER, audience=AUDIENCE
        )
        assert claims["sub"] == "tester"
        assert client.get(
            "/auth/me", headers={"Authorization": "Bearer " + token}
        ).json() == {"username": "tester"}
        assert (
            client.get(
                "/auth/me", headers={"Authorization": "Bearer invalid"}
            ).status_code
            == 401
        )


def test_expired_or_wrong_audience_token_is_rejected(
    rag_service: RagService, auth_secret: str
) -> None:
    now = datetime.now(UTC)
    with TestClient(create_app(rag_service)) as client:
        for expiration, audience in [
            (now - timedelta(minutes=1), AUDIENCE),
            (now + timedelta(minutes=1), "different-service"),
        ]:
            token = jwt.encode(
                {
                    "sub": "tester",
                    "iat": now - timedelta(minutes=2),
                    "exp": expiration,
                    "iss": ISSUER,
                    "aud": audience,
                },
                auth_secret,
                algorithm=ALGORITHM,
            )
            assert (
                client.get(
                    "/auth/me", headers={"Authorization": "Bearer " + token}
                ).status_code
                == 401
            )


def test_openapi_documents_jwt_and_request_response_schemas(
    rag_service: RagService,
) -> None:
    with TestClient(create_app(rag_service)) as client:
        document = client.get("/openapi.json").json()
    paths = document["paths"]
    assert (
        paths["/forward"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["$ref"]
        == "#/components/schemas/ForwardRequest"
    )
    assert {"200", "400", "422", "502", "503", "504"} <= set(
        paths["/forward"]["post"]["responses"]
    )
    assert paths["/auth/me"]["get"]["security"]
    assert "security" not in paths["/forward"]["post"]
    scheme = document["components"]["securitySchemes"]["OAuth2PasswordBearer"]
    assert scheme["flows"]["password"]["tokenUrl"] == "auth/token"


def test_health_when_only_generator_is_unavailable(
    rag_service: RagService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rag_service, "_generator_ready", lambda: False)
    with TestClient(create_app(rag_service)) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "corpus_ready": True,
        "generator_ready": False,
        "database_ready": True,
    }


def test_auth_without_configuration_fails_closed(
    rag_service: RagService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("YEARPROJ_API_USERNAME", raising=False)
    monkeypatch.delenv("YEARPROJ_API_JWT_SECRET", raising=False)
    monkeypatch.delenv("YEARPROJ_API_PASSWORD_HASH", raising=False)
    with TestClient(create_app(rag_service)) as client:
        assert client.get("/auth/me").status_code == 401
        assert (
            client.post(
                "/auth/token", data={"username": "admin", "password": "test"}
            ).status_code
            == 503
        )


def _login(client: TestClient, username: str = "tester") -> dict[str, str]:
    response = client.post(
        "/auth/token", data={"username": username, "password": "test-password"}
    )
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_history_persisted_and_clear_requires_admin(
    rag_service: RagService, auth_secret: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("YEARPROJ_API_READER_USERNAME", "reader")
    monkeypatch.setenv(
        "YEARPROJ_API_READER_PASSWORD_HASH",
        PasswordHash.recommended().hash("test-password"),
    )
    with TestClient(create_app(rag_service)) as client:
        assert client.get("/stats").json() == {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "duration_ms": {"mean": None, "p50": None, "p95": None, "p99": None},
            "answer_statuses": {
                "answered": 0,
                "partial": 0,
                "needs_clarification": 0,
                "insufficient_evidence": 0,
                "unclassified": 0,
            },
        }
        answer = client.post("/forward", json=QUESTION)
        assert answer.status_code == 200
        assert (
            client.post("/forward", json={**QUESTION, "brand": "OTHER"}).status_code
            == 200
        )
        assert client.post("/forward", json={}).status_code == 422
        assert client.get("/history").status_code == 401
        assert client.delete("/history").status_code == 401
        reader = _login(client, "reader")
        assert client.delete("/history", headers=reader).status_code == 403
        history = client.get(
            "/history", headers=reader, params={"brand": "acme"}
        ).json()
        assert history["total"] == 1
        entry = history["items"][0]
        assert entry["request"] == QUESTION
        assert entry["response"] == answer.json()
        assert entry["status_code"] == 200
        assert entry["duration_ms"] >= 0
        assert entry["created_at"].endswith("Z")
        page = client.get("/history?limit=1&offset=1", headers=reader).json()
        assert page["total"] == 2
        assert len(page["items"]) == 1
        assert page["items"][0]["id"] == entry["id"]
        assert client.get("/history?limit=101", headers=reader).status_code == 422

    # После закрытия приложения новая сессия читает те же записи с диска.
    with TestClient(create_app(rag_service)) as client:
        stats = client.get("/stats").json()
        assert stats["total_calls"] == 2
        assert stats["answer_statuses"]["answered"] == 2
        admin = _login(client)
        assert (
            client.delete(
                "/history", headers={"Authorization": "Bearer fake"}
            ).status_code
            == 401
        )
        assert client.delete("/history", headers=admin).json() == {"deleted": 2}
        stats = client.get("/stats").json()
        assert stats["total_calls"] == 0
        assert all(value == 0 for value in stats["answer_statuses"].values())
        assert client.get("/history", headers=admin).json()["items"] == []
        assert client.delete("/history", headers=admin).json() == {"deleted": 0}


def test_failed_rag_call_is_recorded(
    rag_service: RagService,
    auth_secret: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(_query: object) -> None:
        raise TimeoutError("sensitive exception details")

    monkeypatch.setattr(rag_service._get_pipeline(), "answer", fail)
    with TestClient(create_app(rag_service)) as client:
        response = client.post("/forward", json=QUESTION)
        assert response.status_code == 504
        assert (
            f"rag_failure request_id={response.headers['X-Request-ID']}" in caplog.text
        )
        assert "error_type=TimeoutError" in caplog.text
        assert "sensitive exception details" not in caplog.text
        stats = client.get("/stats").json()
        assert stats["total_calls"] == 1
        assert stats["successful_calls"] == 0
        assert stats["failed_calls"] == 1
        assert all(value == 0 for value in stats["answer_statuses"].values())
        admin = _login(client)
        item = client.get("/history?status_code=504", headers=admin).json()["items"][0]
        assert item["status_code"] == 504
        assert item["response"] is None
        assert item["error_detail"]


def test_stats_quantiles(rag_service: RagService) -> None:
    from sqlalchemy.orm import Session

    from yearproj.api.schemas import ForwardRequest
    from yearproj.api.services.history import record_call

    application = create_app(rag_service)
    with TestClient(application) as client:
        with Session(application.state.db_engine) as session:
            for i in range(1, 21):
                record_call(
                    session,
                    ForwardRequest(question="Тест"),
                    float(i),
                    status_code=200 if i < 20 else 503,
                )
        assert client.get("/stats").json() == {
            "total_calls": 20,
            "successful_calls": 19,
            "failed_calls": 1,
            "duration_ms": {"mean": 10.5, "p50": 10.0, "p95": 19.0, "p99": 20.0},
            "answer_statuses": {
                "answered": 0,
                "partial": 0,
                "needs_clarification": 0,
                "insufficient_evidence": 0,
                "unclassified": 19,
            },
        }


def test_unmigrated_database_returns_503(
    rag_service: RagService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rag_service, "_generator_ready", lambda: True)
    application = create_app(rag_service, db_url=f"sqlite:///{tmp_path / 'empty.db'}")
    with TestClient(application) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert not health.json()["database_ready"]
        assert client.get("/info").status_code == 200
        assert client.get("/stats").status_code == 503
        assert client.post("/forward", json=QUESTION).status_code == 503


def test_new_endpoints_in_openapi(rag_service: RagService) -> None:
    with TestClient(create_app(rag_service)) as client:
        routes = client.get("/openapi.json").json()["paths"]
        assert routes["/history"]["get"]["security"]
        assert routes["/history"]["delete"]["security"]
        assert "403" in routes["/history"]["delete"]["responses"]
        assert "security" not in routes["/stats"]["get"]


def test_answer_statuses_are_separate_from_http_success(
    rag_service: RagService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from yearproj.api.schemas import ForwardRequest

    result = rag_service.answer(ForwardRequest(**QUESTION))
    statuses = ("answered", "partial", "needs_clarification", "insufficient_evidence")
    replies = iter(result.model_copy(update={"status": status}) for status in statuses)
    monkeypatch.setattr(rag_service, "answer", lambda _request: next(replies))
    with TestClient(create_app(rag_service)) as client:
        for status in statuses:
            response = client.post("/forward", json=QUESTION)
            assert response.status_code == 200
            assert response.json()["status"] == status
        assert client.post("/forward", json={}).status_code == 422
        stats = client.get("/stats").json()
        assert stats["total_calls"] == stats["successful_calls"] == 4
        assert stats["failed_calls"] == 0
        assert stats["answer_statuses"] == {
            **dict.fromkeys(statuses, 1),
            "unclassified": 0,
        }


def test_request_ids_and_logs_do_not_include_request_content(
    rag_service: RagService, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="uvicorn.error.yearproj")
    with TestClient(create_app(rag_service)) as client:
        response = client.post(
            "/forward",
            json={**QUESTION, "question": "private-question-284"},
            headers={
                "Authorization": "Bearer private-token-284",
                "X-Request-ID": "client-id",
            },
        )
        invalid = client.post("/forward", json={})
        missing = client.get("/not-a-route/private-path-284?secret=private-query-284")
    assert response.status_code == 200
    assert invalid.status_code == 422
    assert missing.status_code == 404
    ids = {item.headers["X-Request-ID"] for item in (response, invalid, missing)}
    assert len(ids) == 3
    for request_id in ids:
        assert UUID(hex=request_id).version == 4
        assert f"http_request request_id={request_id}" in caplog.text
    request_id = response.headers["X-Request-ID"]
    assert f"rag_result request_id={request_id} rag_status=answered" in caplog.text
    assert "route=/forward status_code=200" in caplog.text
    assert "route=/forward status_code=422" in caplog.text
    assert "route=<unmatched> status_code=404" in caplog.text
    assert "model=test-generator" in caplog.text
    assert "generation_ms=" in caplog.text
    records = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error.yearproj"
    )
    for value in (
        "private-question-284",
        "private-token-284",
        "private-path-284",
        "private-query-284",
        "client-id",
    ):
        assert value not in records

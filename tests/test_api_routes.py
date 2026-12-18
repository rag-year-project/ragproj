"""API-контракт, настоящая цепочка RAG с управляемым генератором, JWT."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe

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
    assert response.status_code == 200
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

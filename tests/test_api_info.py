"""Тесты HTTP-контракта сервиса; не требуют корпуса, сети и llama.cpp."""

from fastapi.testclient import TestClient

from yearproj.api.main import app
from yearproj.api.schemas import InfoResponse
from yearproj.config import RELEASE


def test_info_returns_typed_metadata() -> None:
    with TestClient(app) as client:
        response = client.get("/info")

    assert response.status_code == 200
    info = InfoResponse.model_validate(response.json())
    assert info.name
    assert info.description
    assert info.corpus_version == RELEASE
    assert info.default_retriever == "bm25"
    assert info.default_generator == "qwen2.5-0.5b-instruct-q4_k_m"


def test_docs_and_openapi_describe_info() -> None:
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        response = client.get("/openapi.json")

    assert response.status_code == 200
    document = response.json()
    schema = document["paths"]["/info"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert schema["$ref"] == "#/components/schemas/InfoResponse"

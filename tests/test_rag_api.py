from fastapi.testclient import TestClient
import pytest

from app.database import get_db
from app.main import app
from app.schemas import LatencyMetrics, QueryResponse, SourcePassage


class _DummySession:
    pass


def _override_get_db():
    yield _DummySession()


@pytest.fixture
def client():
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_query_validation_rejects_blank_question(client: TestClient):
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422


def test_query_validation_rejects_too_short_question(client: TestClient):
    response = client.post("/query", json={"question": "a"})
    assert response.status_code == 422


def test_query_returns_grounded_answer_with_sources(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_resp = QueryResponse(
        question="Ist ein Wasserschaden durch eine defekte Waschmaschine versichert?",
        answered=True,
        refusal_reason=None,
        answer="Ja, ein Wasserschaden durch eine defekte Waschmaschine ist gemäß § 2 Abs. 2 versichert, wenn ein Sachschaden am versicherten Hausrat entsteht.",
        model="claude-haiku-4-5",
        sources=[
            SourcePassage(
                chunk_id=2,
                document_name="hausrat_bedingungen_de.md",
                section_title="§ 2 Leitungswasser – Waschmaschinen und Haushaltsgeräte",
                chunk_index=1,
                cosine_distance=0.21,
                similarity_score=0.79,
                excerpt="2. Ein Wasserschaden durch eine defekte Waschmaschine ist versichert...",
            )
        ],
        latency=LatencyMetrics(retrieval_ms=12.4, generation_ms=410.2, total_ms=422.6),
    )

    monkeypatch.setattr("app.main.run_rag_query", lambda **kwargs: mock_resp)

    response = client.post(
        "/query",
        json={"question": "Ist ein Wasserschaden durch eine defekte Waschmaschine versichert?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answered"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_name"] == "hausrat_bedingungen_de.md"
    assert "latency" in data


def test_query_refuses_when_information_missing(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_refusal = QueryResponse(
        question="Deckt die Versicherung Erdbeben ab?",
        answered=False,
        refusal_reason="Model declined to answer based on insufficient context in policy documents.",
        answer="Die vorliegenden Versicherungsbedingungen enthalten keine Informationen zu Erdbeben.",
        model="claude-haiku-4-5",
        sources=[],
        latency=LatencyMetrics(retrieval_ms=15.0, generation_ms=0.0, total_ms=15.0),
    )

    monkeypatch.setattr("app.main.run_rag_query", lambda **kwargs: mock_refusal)

    response = client.post("/query", json={"question": "Deckt die Versicherung Erdbeben ab?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answered"] is False
    assert data["sources"] == []

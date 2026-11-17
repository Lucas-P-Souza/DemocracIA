from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from democracia.api.app import app
from democracia.schemas import Answer, Chunk, Citation, RetrievedChunk, Statement


def test_list_candidates() -> None:
    client = TestClient(app)
    response = client.get("/api/candidates")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 3
    slugs = [c["slug"] for c in data]
    assert "lula" in slugs
    assert "flavio-bolsonaro" in slugs
    assert "zema" in slugs


def test_list_themes() -> None:
    client = TestClient(app)
    response = client.get("/api/comparisons/themes")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    theme_ids = {theme["id"] for theme in data}
    assert "health" in theme_ids
    assert "others" not in theme_ids


def test_get_comparison_existing_and_missing() -> None:
    client = TestClient(app)
    response = client.get("/api/comparisons/public_security")
    assert response.status_code == 200
    data = response.json()
    assert data["theme"] == "public_security"

    missing_response = client.get("/api/comparisons/non_existing_theme_123")
    assert missing_response.status_code == 404


def test_get_game_questions() -> None:
    client = TestClient(app)
    response = client.get("/api/game/questions")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 40


def test_chat_endpoint_abstention() -> None:
    client = TestClient(app)

    fake_ans = Answer(
        question="Pergunta de teste",
        abstain=True,
        abstain_reason="O plano não aborda o tema com relevância suficiente.",
        verified_statements=[],
        sources=[],
    )

    with patch("democracia.api.app.answer", return_value=fake_ans):
        response = client.post(
            "/api/chat",
            json={"question": "Tema inventado", "candidates": ["lula"]},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["abstain"] is True
    assert "não aborda" in data["abstain_reason"]


def test_chat_endpoint_verified_statements() -> None:
    client = TestClient(app)

    chunk = Chunk(
        chunk_id="chunk_test_1",
        candidate="lula",
        party="PT",
        start_page=12,
        end_page=12,
        section_path="Segurança",
        chunk_type="text",
        text="Proposta sobre segurança pública e desarticulação do crime.",
        token_count=30,
    )
    stmt = Statement(
        text="Criação do Ministério da Segurança Pública.",
        citations=[Citation(chunk_id="chunk_test_1", literal_excerpt="segurança pública")],
    )
    fake_ans = Answer(
        question="Proposta de segurança",
        abstain=False,
        abstain_reason=None,
        verified_statements=[stmt],
        sources=[RetrievedChunk(chunk=chunk, rerank_score=0.9)],
    )

    with patch("democracia.api.app.answer", return_value=fake_ans):
        response = client.post(
            "/api/chat",
            json={"question": "Qual a proposta de segurança?", "candidates": ["lula"]},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["abstain"] is False
    assert len(data["verified_statements"]) == 1
    assert len(data["sources"]) == 1
    assert data["sources"][0]["chunk_id"] == "chunk_test_1"

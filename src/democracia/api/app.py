from __future__ import annotations

from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from democracia.comparator.build import load_comparator_themes, load_comparison
from democracia.game.build_questions import load_game_questions
from democracia.generation.llm_client import get_llm_client
from democracia.generation.pipeline import answer
from democracia.generation.query_rewrite import rewrite_query
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.schemas import Candidate
from democracia.settings import PROJECT_ROOT, settings

app = FastAPI(
    title="DemocracIA API",
    description="Factual, auditable API for 2026 Brazilian Presidential Government Plans.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_cached_embedder: Embedder | None = None
_cached_reranker: Reranker | None = None


def get_shared_embedder() -> Embedder:
    global _cached_embedder
    if _cached_embedder is None:
        _cached_embedder = Embedder(settings.embed_model, device="cpu", fp16=False)
    return _cached_embedder


def get_shared_reranker() -> Reranker:
    global _cached_reranker
    if _cached_reranker is None:
        _cached_reranker = Reranker(settings.rerank_model, device="cuda", fp16=True)
    return _cached_reranker


class ChatHistoryEntry(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    candidates: list[str] | None = None
    history: list[ChatHistoryEntry] = Field(default_factory=list)


class SourcePayload(BaseModel):
    chunk_id: str
    candidate: str
    page: int
    section: str
    text: str


class ChatResponse(BaseModel):
    original_question: str
    rewritten_question: str
    abstain: bool
    abstain_reason: str | None = None
    verified_statements: list[dict[str, Any]] = Field(default_factory=list)
    discarded_statements_count: int = 0
    sources: list[SourcePayload] = Field(default_factory=list)


@app.get("/api/candidates", response_model=list[Candidate])
def list_candidates() -> list[Candidate]:
    config_file = PROJECT_ROOT / "config" / "candidates.yaml"
    if not config_file.exists():
        return []
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return [Candidate(**c) for c in data.get("candidates", [])]


@app.post("/api/chat", response_model=ChatResponse)
def handle_chat(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history_dicts = [{"role": h.role, "content": h.content} for h in payload.history]
    llm_client = get_llm_client(component="chatbot")

    rewritten = rewrite_query(question, history_dicts, client=llm_client)

    embedder = get_shared_embedder()
    reranker = get_shared_reranker()

    result = answer(
        question=rewritten,
        candidates=payload.candidates if payload.candidates else None,
        client=llm_client,
        embedder=embedder,
        reranker=reranker,
    )

    sources_out: list[SourcePayload] = []
    chunk_to_source_index: dict[str, int] = {}
    for s in result.sources:
        cid = s.chunk.chunk_id
        if cid in chunk_to_source_index:
            continue
        new_index = len(sources_out) + 1
        chunk_to_source_index[cid] = new_index
        sources_out.append(
            SourcePayload(
                chunk_id=cid,
                candidate=s.chunk.candidate,
                page=s.chunk.start_page,
                section=s.chunk.section_path,
                text=s.chunk.text,
            )
        )

    verified_out: list[dict[str, Any]] = []
    candidates_meta = {c.slug: c for c in list_candidates()}

    for stmt in result.verified_statements:
        cand_slug = stmt.candidate or ""
        c_meta = candidates_meta.get(cand_slug)
        citations_payload: list[dict[str, Any]] = []
        for cit in stmt.citations:
            s_idx = chunk_to_source_index.get(cit.chunk_id, 1)
            citations_payload.append(
                {
                    "chunk_id": cit.chunk_id,
                    "literal_excerpt": cit.literal_excerpt,
                    "source_index": s_idx,
                }
            )

        verified_out.append(
            {
                "candidate": cand_slug,
                "candidate_name": (
                    c_meta.ballot_name or c_meta.name
                    if c_meta
                    else cand_slug.replace("-", " ").title()
                ),
                "party": c_meta.party_acronym if c_meta else "",
                "text": stmt.text,
                "citations": citations_payload,
            }
        )

    return ChatResponse(
        original_question=question,
        rewritten_question=rewritten,
        abstain=result.abstain,
        abstain_reason=result.abstain_reason,
        verified_statements=verified_out,
        discarded_statements_count=result.discarded_statements_count,
        sources=sources_out,
    )


@app.get("/api/comparisons/themes")
def list_themes() -> list[dict[str, Any]]:
    return load_comparator_themes()


@app.get("/api/comparisons/{theme_id}")
def get_comparison(theme_id: str) -> dict[str, Any]:
    data = load_comparison(theme_id)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Comparison data for theme '{theme_id}' not found.",
        )
    return data


@app.get("/api/game/questions")
def get_game_questions() -> list[dict[str, Any]]:
    questions = load_game_questions()
    return [q.model_dump() for q in questions]


frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

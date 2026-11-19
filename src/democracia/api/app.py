from __future__ import annotations

import logging
import random
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from democracia.candidates import load_candidates
from democracia.comparator.build import (
    StaleComparisonError,
    index_fingerprint_if_present,
    load_comparator_themes,
    load_comparison,
)
from democracia.game.build_questions import load_game_questions
from democracia.game.engine import GameQuestion, select_game_questions
from democracia.generation.llm_client import LLMUnavailableError, get_llm_client
from democracia.generation.pipeline import answer
from democracia.generation.query_rewrite import rewrite_query
from democracia.generation.reporting import describe_llm_error, describe_skipped_candidates
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.schemas import Candidate, DiscardReason
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000
MAX_HISTORY_ENTRIES = 10
MAX_HISTORY_ENTRY_CHARS = 2000
MAX_GAME_ROUND_QUESTIONS = 20
GAME_OPTIONS_PER_QUESTION = 4

INDEX_MISSING_DETAIL = (
    "O índice de busca ainda não foi construído. Execute `make ingest` e `make index` "
    "antes de usar o chat."
)

app = FastAPI(
    title="DemocracIA API",
    description="Question answering over the 2026 Brazilian presidential government plans.",
    version="1.0.0",
)

if "*" in settings.api_cors_origins:
    raise ValueError("API_CORS_ORIGINS must list explicit origins; a wildcard is not allowed.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    @property
    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._hits)

    def allow(self, client_id: str, limit: int, window_seconds: float) -> bool:
        now = time.monotonic()
        with self._lock:
            if now - self._last_sweep >= window_seconds:
                self._evict_idle(now, window_seconds)
            hits = self._hits[client_id]
            while hits and now - hits[0] >= window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True

    def _evict_idle(self, now: float, window_seconds: float) -> None:
        idle = [key for key, hits in self._hits.items() if now - hits[-1] >= window_seconds]
        for key in idle:
            del self._hits[key]
        self._last_sweep = now

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()


def _client_id(request: Request) -> str:
    if settings.api_trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for", "")
        # The rightmost entry is the one appended by our own proxy; earlier ones are
        # client-supplied.
        if address := forwarded.rsplit(",", 1)[-1].strip():
            return address
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(request: Request) -> None:
    limit = settings.api_rate_limit_requests
    if limit <= 0:
        return
    client_id = _client_id(request)
    if not rate_limiter.allow(client_id, limit, settings.api_rate_limit_window_seconds):
        raise HTTPException(
            status_code=429,
            detail="Muitas requisições em pouco tempo. Aguarde um instante e tente novamente.",
        )


_model_lock = threading.Lock()
_cached_embedder: Embedder | None = None
_cached_reranker: Reranker | None = None


def get_shared_embedder() -> Embedder:
    global _cached_embedder
    with _model_lock:
        if _cached_embedder is None:
            _cached_embedder = Embedder(settings.embed_model, device="cpu", fp16=False)
        return _cached_embedder


def get_shared_reranker() -> Reranker:
    global _cached_reranker
    with _model_lock:
        if _cached_reranker is None:
            _cached_reranker = Reranker(settings.rerank_model, device="cuda", fp16=True)
        return _cached_reranker


def index_chunks_file() -> Path:
    return settings.index_dir / "chunks.jsonl"


def count_indexed_chunks(chunks_file: Path) -> int:
    if not chunks_file.exists():
        return 0
    with open(chunks_file, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def is_index_ready() -> bool:
    chunks_file = index_chunks_file()
    return chunks_file.exists() and chunks_file.stat().st_size > 0


QuestionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]
HistoryText = Annotated[str, StringConstraints(max_length=MAX_HISTORY_ENTRY_CHARS)]


class ChatHistoryEntry(BaseModel):
    role: Literal["user", "assistant"]
    content: HistoryText


class ChatRequest(BaseModel):
    question: QuestionText
    candidates: list[str] | None = None
    history: list[ChatHistoryEntry] = Field(default_factory=list, max_length=MAX_HISTORY_ENTRIES)


class SourcePayload(BaseModel):
    chunk_id: str
    candidate: str
    page: int
    section: str
    text: str


class CitationPayload(BaseModel):
    chunk_id: str
    literal_excerpt: str
    source_index: int


class StatementPayload(BaseModel):
    candidate: str
    candidate_name: str
    party: str
    status_note: str | None = None
    text: str
    citations: list[CitationPayload]


class ChatResponse(BaseModel):
    original_question: str
    rewritten_question: str
    abstain: bool
    abstain_reason: str | None = None
    verified_statements: list[StatementPayload] = Field(default_factory=list)
    discarded_statements_count: int = 0
    discard_reasons: dict[DiscardReason, int] = Field(default_factory=dict)
    skipped_candidates: list[str] = Field(default_factory=list)
    notice: str | None = None
    sources: list[SourcePayload] = Field(default_factory=list)


class ThemePayload(BaseModel):
    id: str
    name: str
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class GameRoundQuestion(BaseModel):
    id: str
    masked_text: str
    theme: str
    options: list[str]


class GameAnswerRequest(BaseModel):
    question_id: str
    guessed_candidate: str


class GameCandidatePayload(BaseModel):
    slug: str
    name: str
    party: str
    status_note: str | None = None


class GameAnswerResponse(BaseModel):
    correct: bool
    correct_candidate: GameCandidatePayload
    original_text: str
    page: int | None = None
    section: str = ""


class StatsResponse(BaseModel):
    candidates: int
    indexed_chunks: int
    comparison_themes: int
    game_questions: int
    chat_model: str
    comparator_model: str
    embed_model: str
    rerank_model: str


def _validation_detail(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "Requisição inválida."
    loc = tuple(str(part) for part in errors[0].get("loc", ()))
    field = loc[1] if len(loc) > 1 else ""
    if field == "question":
        return f"A pergunta deve ter entre 1 e {MAX_QUESTION_CHARS} caracteres."
    if field == "history":
        if len(loc) == 2:
            return f"O histórico aceita no máximo {MAX_HISTORY_ENTRIES} mensagens."
        if loc[-1] == "role":
            return "Cada mensagem do histórico deve ter o papel 'user' ou 'assistant'."
        return (
            f"Cada mensagem do histórico deve ter no máximo {MAX_HISTORY_ENTRY_CHARS} caracteres."
        )
    if field == "candidates":
        return "A lista de candidatos deve conter apenas identificadores em texto."
    return "Requisição inválida."


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": _validation_detail(exc)})


@app.get("/api/candidates", response_model=list[Candidate])
def list_candidates() -> list[Candidate]:
    return load_candidates()


def _count_game_questions() -> int:
    try:
        return len(load_game_questions())
    except FileNotFoundError:
        return 0


@app.get("/api/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    fingerprint = index_fingerprint_if_present()
    served = 0
    for theme in load_comparator_themes():
        try:
            served += load_comparison(theme["id"], expected_fingerprint=fingerprint) is not None
        except StaleComparisonError:
            continue
    return StatsResponse(
        candidates=len(load_candidates()),
        indexed_chunks=count_indexed_chunks(index_chunks_file()),
        comparison_themes=served,
        game_questions=_count_game_questions(),
        chat_model=settings.llm_model,
        comparator_model=settings.comparator_model,
        embed_model=settings.embed_model,
        rerank_model=settings.rerank_model,
    )


@app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
def handle_chat(payload: ChatRequest) -> ChatResponse:
    deadline = time.monotonic() + settings.chat_request_budget_seconds
    candidates_meta = {c.slug: c for c in load_candidates()}

    target_candidates: list[str] | None = None
    if payload.candidates is not None:
        if not payload.candidates:
            raise HTTPException(status_code=400, detail="Selecione ao menos um candidato.")
        unknown = sorted(set(payload.candidates) - candidates_meta.keys())
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Candidato(s) desconhecido(s): {', '.join(unknown)}.",
            )
        target_candidates = list(dict.fromkeys(payload.candidates))

    if not is_index_ready():
        raise HTTPException(status_code=503, detail=INDEX_MISSING_DETAIL)

    history = [{"role": h.role, "content": h.content} for h in payload.history]
    llm_client = get_llm_client(component="chatbot")

    try:
        rewritten = rewrite_query(payload.question, history, client=llm_client)
        result = answer(
            question=rewritten,
            candidates=target_candidates,
            client=llm_client,
            embedder=get_shared_embedder(),
            reranker=get_shared_reranker(),
            deadline=deadline,
        )
    except LLMUnavailableError as exc:
        logger.error("Chat request failed because the LLM is unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=describe_llm_error(exc)) from exc

    sources_out: list[SourcePayload] = []
    chunk_to_source_index: dict[str, int] = {}
    for s in result.sources:
        cid = s.chunk.chunk_id
        if cid in chunk_to_source_index:
            continue
        chunk_to_source_index[cid] = len(sources_out) + 1
        sources_out.append(
            SourcePayload(
                chunk_id=cid,
                candidate=s.chunk.candidate,
                page=s.chunk.start_page,
                section=s.chunk.section_path,
                text=s.chunk.text,
            )
        )

    def source_index_for(chunk_id: str) -> int:
        try:
            return chunk_to_source_index[chunk_id]
        except KeyError as exc:
            raise RuntimeError(f"Citation references unknown source chunk {chunk_id}.") from exc

    verified_out: list[StatementPayload] = []
    for stmt in result.verified_statements:
        slug = stmt.candidate or ""
        meta = candidates_meta.get(slug)
        verified_out.append(
            StatementPayload(
                candidate=slug,
                candidate_name=(
                    (meta.ballot_name or meta.name) if meta else slug.replace("-", " ").title()
                ),
                party=meta.party_acronym if meta else "",
                status_note=meta.status_note if meta else None,
                text=stmt.text,
                citations=[
                    CitationPayload(
                        chunk_id=cit.chunk_id,
                        literal_excerpt=cit.literal_excerpt,
                        source_index=source_index_for(cit.chunk_id),
                    )
                    for cit in stmt.citations
                ],
            )
        )

    skipped_names = [
        (meta.ballot_name or meta.name) if (meta := candidates_meta.get(slug)) else slug
        for slug in result.skipped_candidates
    ]
    return ChatResponse(
        original_question=payload.question,
        rewritten_question=rewritten,
        abstain=result.abstain,
        abstain_reason=result.abstain_reason,
        verified_statements=verified_out,
        discarded_statements_count=result.discarded_statements_count,
        discard_reasons=result.discard_reasons,
        skipped_candidates=result.skipped_candidates,
        notice=None if result.abstain else describe_skipped_candidates(skipped_names) or None,
        sources=sources_out,
    )


@app.get("/api/comparisons/themes", response_model=list[ThemePayload])
def list_themes() -> list[ThemePayload]:
    return [ThemePayload.model_validate(t) for t in load_comparator_themes()]


@app.get("/api/comparisons/{theme_id}", dependencies=[Depends(enforce_rate_limit)])
def get_comparison(theme_id: str) -> dict[str, Any]:
    try:
        data = load_comparison(theme_id, expected_fingerprint=index_fingerprint_if_present())
    except StaleComparisonError as exc:
        logger.error("%s", exc)
        raise HTTPException(
            status_code=503,
            detail="As comparações foram geradas com outro índice e precisam ser reconstruídas.",
        ) from exc
    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Comparação para o tema '{theme_id}' não encontrada.",
        )
    covered = data.get("candidates")
    covered_slugs = covered.keys() if isinstance(covered, dict) else set()
    data["missing_candidates"] = [c.slug for c in load_candidates() if c.slug not in covered_slugs]
    return data


def _load_game_bank() -> list[GameQuestion]:
    try:
        return load_game_questions()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="O banco de perguntas do jogo ainda não foi gerado."
        ) from exc


def _round_options(correct: str, slugs: list[str], rng: random.Random) -> list[str]:
    """The author plus uniformly drawn distractors, shuffled.

    `slugs` should list registered candidates only: a rejected or withdrawn candidate as a
    distractor would be a giveaway or an error, since players know the field.
    """
    distractors = rng.sample(
        [slug for slug in slugs if slug != correct],
        min(GAME_OPTIONS_PER_QUESTION - 1, len(slugs) - 1),
    )
    options = [correct, *distractors]
    rng.shuffle(options)
    return options


@app.get("/api/game/round", response_model=list[GameRoundQuestion])
def get_game_round(
    n: Annotated[int, Query(ge=1, le=MAX_GAME_ROUND_QUESTIONS)] = 10,
) -> list[GameRoundQuestion]:
    """Draw a round without exposing answers: each question carries only its masked text,
    theme and answer options, with the author among uniformly drawn distractors."""
    try:
        selected = select_game_questions(_load_game_bank(), num_questions=n)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    slugs = [c.slug for c in load_candidates() if c.status == "registered"]
    rng = random.Random()
    return [
        GameRoundQuestion(
            id=q.id,
            masked_text=q.masked_text,
            theme=q.theme,
            options=_round_options(q.correct_candidate, slugs, rng),
        )
        for q in selected
    ]


@app.post(
    "/api/game/answer",
    response_model=GameAnswerResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def answer_game_question(payload: GameAnswerRequest) -> GameAnswerResponse:
    """Check one guess against the bank.

    Stateless by design: the server keeps no round, so a guess can be checked any number
    of times and the answer can be revealed for any question id. The game has no stakes
    beyond the player's own score, which the client tracks.
    """
    question = next((q for q in _load_game_bank() if q.id == payload.question_id), None)
    if question is None:
        raise HTTPException(status_code=404, detail="Pergunta do jogo não encontrada.")
    candidates = {c.slug: c for c in load_candidates()}
    if payload.guessed_candidate not in candidates:
        raise HTTPException(status_code=400, detail="Candidato desconhecido.")
    author = candidates.get(question.correct_candidate)
    if author is None:
        raise HTTPException(status_code=500, detail="Autor da pergunta não está configurado.")
    return GameAnswerResponse(
        correct=payload.guessed_candidate == question.correct_candidate,
        correct_candidate=GameCandidatePayload(
            slug=author.slug,
            name=author.ballot_name or author.name,
            party=author.party_acronym,
            status_note=author.status_note,
        ),
        original_text=question.original_text,
        page=question.source.get("page"),
        section=str(question.source.get("section", "")),
    )


frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

from typing import Literal

from pydantic import BaseModel

AbstainCode = Literal[
    "below_relevance_gate",
    "model_found_no_basis",
    "invalid_model_output",
    "no_verified_statements",
    "time_budget_exceeded",
]
DiscardReason = Literal[
    "unverified_citation",
    "unsupported_number",
    "unsupported_statement",
    "topic_drift",
    "cross_attribution",
    "duplicate",
    "statement_form",
    "past_action",
]
CandidateStatus = Literal["registered", "rejected", "withdrawn"]


class Candidate(BaseModel):
    slug: str
    name: str
    ballot_name: str | None = None
    party: str
    party_acronym: str
    number: int | None = None
    pdf_filename: str
    source_url: str | None = None
    status: CandidateStatus = "registered"
    status_note: str | None = None
    aliases: list[str] = []


class PageText(BaseModel):
    candidate: str
    page_number: int
    markdown: str
    extraction_method: Literal["layout", "ocr"]
    char_count: int


class Block(BaseModel):
    candidate: str
    page_number: int
    section_path: str
    block_type: Literal["paragraph", "list", "table"]
    text: str


class Chunk(BaseModel):
    chunk_id: str
    candidate: str
    party: str
    start_page: int
    end_page: int
    section_path: str
    chunk_type: Literal["text", "table", "list"]
    text: str
    embedding_text: str = ""
    token_count: int
    theme: str | None = None
    theme_score: float | None = None
    is_proposal: bool | None = None
    proposal_score: float | None = None


class RetrievedChunk(BaseModel):
    chunk: Chunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Citation(BaseModel):
    chunk_id: str
    literal_excerpt: str


class Statement(BaseModel):
    candidate: str | None = None
    text: str
    citations: list[Citation]


class GeneratedAnswer(BaseModel):
    no_base: bool
    statements: list[Statement]


class ExtractedProposals(BaseModel):
    # Schema-constrained decoding emits keys in this order; asking for statements before
    # no_base keeps the model from committing to an abstention before it reads the context.
    statements: list[Statement]
    no_base: bool


class Answer(BaseModel):
    question: str
    abstain: bool
    abstain_reason: str | None = None
    abstain_code: AbstainCode | None = None
    verified_statements: list[Statement] = []
    discarded_statements_count: int = 0
    discard_reasons: dict[DiscardReason, int] = {}
    skipped_candidates: list[str] = []
    sources: list[RetrievedChunk] = []

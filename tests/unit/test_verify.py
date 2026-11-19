from democracia.generation.verify import verify_answer
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement


def _retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate="lula",
        party="PT",
        start_page=31,
        end_page=31,
        section_path="Plano de Governo / Propostas",
        chunk_type="text",
        text=text,
        token_count=len(text.split()),
    )
    return RetrievedChunk(chunk=chunk, rerank_score=0.9)


def _verified_span(text: str, excerpt: str) -> str | None:
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Lula propõe a medida.",
                citations=[Citation(chunk_id="c1", literal_excerpt=excerpt)],
            )
        ],
    )
    verified, _ = verify_answer(generated, [_retrieved("c1", text)])
    return verified[0].citations[0].literal_excerpt if verified else None


def test_excerpt_cannot_start_or_end_inside_a_number() -> None:
    text = (
        "O Pé-de-Meia atenderá 1.500.000 estudantes do ensino médio público, "
        "com meta de inflação de 3,5% ao ano."
    )

    assert _verified_span(text, "500.000 estudantes do ensino médio público") is None
    assert _verified_span(text, "000 estudantes do ensino médio público") is None
    assert (
        _verified_span(text, "estudantes do ensino médio público, com meta de inflação de 3")
        is None
    )
    assert _verified_span(text, "atenderá 1.500.000 estudantes do ensino médio") is not None
    assert _verified_span(text, "com meta de inflação de 3,5% ao ano") is not None

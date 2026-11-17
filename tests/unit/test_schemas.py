import pytest
from pydantic import ValidationError

from democracia.schemas import Candidate, Citation, GeneratedAnswer, Statement


def test_valid_candidate() -> None:
    candidate = Candidate(
        slug="silva-2026",
        name="João Silva",
        party="Partido Teste",
        party_acronym="PTST",
        pdf_filename="silva.pdf",
    )
    assert candidate.slug == "silva-2026"
    assert candidate.number is None
    assert candidate.aliases == []
    assert candidate.status == "registered"
    assert candidate.status_note is None


def test_candidate_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        Candidate(
            slug="silva-2026",
            name="João Silva",
            party="Partido Teste",
            party_acronym="PTST",
            pdf_filename="silva.pdf",
            status="suspended",  # type: ignore[arg-type]
        )


def test_invalid_candidate_missing_required_fields() -> None:
    with pytest.raises(ValidationError):
        Candidate(slug="test", name="Test", pdf_filename="t.pdf")  # type: ignore[call-arg]


def test_generated_answer_schema() -> None:
    answer = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Ampliação da rede hospitalar.",
                citations=[
                    Citation(
                        chunk_id="chunk_001",
                        literal_excerpt="construiremos 10 novos hospitais regionais",
                    )
                ],
            )
        ],
    )
    assert not answer.no_base
    assert len(answer.statements) == 1
    assert answer.statements[0].citations[0].chunk_id == "chunk_001"

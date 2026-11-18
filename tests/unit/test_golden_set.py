import json
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from democracia.evaluation.golden_set import (
    GoldenItem,
    contains_term,
    extract_page_texts,
    is_toc_page,
    load_golden_set,
    validate_golden_set,
)
from democracia.textutils import normalize

THEMES = {"health", "education", "public_security"}
EXCERPT = (
    "Ampliaremos o atendimento das equipes de saúde da família nas regiões de maior vulnerabilidade"
)


def _answerable(**overrides: object) -> GoldenItem:
    data: dict[str, object] = {
        "id": "ans-001",
        "question": "Como o plano pretende fortalecer a atenção básica?",
        "candidate": "cand-a",
        "type": "answerable",
        "theme": "health",
        "expected_pages": [2, 2],
        "key_excerpt": EXCERPT,
    }
    data.update(overrides)
    return GoldenItem.model_validate(data)


def _not_addressed(**overrides: object) -> GoldenItem:
    data: dict[str, object] = {
        "id": "na-001",
        "question": "Qual é a posição do plano sobre as escolas cívico-militares?",
        "candidate": "cand-a",
        "type": "not_addressed",
        "theme": "education",
        "note": "O tema aparece apenas no plano do candidato B.",
        "keywords": ["cívico-militar", "escolas militares"],
        "addressed_by": ["cand-b"],
    }
    data.update(overrides)
    return GoldenItem.model_validate(data)


def _comparative(**overrides: object) -> GoldenItem:
    data: dict[str, object] = {
        "id": "cmp-001",
        "question": "O que os candidatos propõem para a atenção básica?",
        "candidate": None,
        "type": "comparative",
        "theme": "health",
        "note": "Planos com conteúdo relevante: A e B.",
        "keywords": ["saúde da família"],
        "addressed_by": ["cand-a", "cand-b"],
    }
    data.update(overrides)
    return GoldenItem.model_validate(data)


@pytest.fixture
def pdf_pages() -> dict[str, list[str]]:
    return {
        "cand-a": [
            normalize("Apresentação do plano de governo."),
            normalize(f"Saúde. {EXCERPT}, com prontuário eletrônico integrado."),
        ],
        "cand-b": [
            normalize("Educação. Vamos ampliar as escolas cívico-militares em todos os estados."),
            normalize("Saúde. Mais equipes de saúde da família nos municípios do interior."),
        ],
    }


@pytest.fixture
def chunk_texts() -> dict[str, list[str]]:
    return {
        "cand-a": [normalize(f"**Saúde** {EXCERPT}, com prontuário eletrônico integrado.")],
        "cand-b": [normalize("Vamos ampliar as escolas cívico-militares em todos os estados.")],
    }


def test_load_golden_set_filters_by_type(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    rows = [_answerable(), _not_addressed(), _comparative()]
    path.write_text(
        "\n".join(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) for row in rows)
        + "\n\n",
        encoding="utf-8",
    )

    assert [item.id for item in load_golden_set(path)] == ["ans-001", "na-001", "cmp-001"]
    filtered = load_golden_set(path, types=("answerable", "not_addressed"))
    assert [item.type for item in filtered] == ["answerable", "not_addressed"]
    assert filtered[0].expected_pages == (2, 2)


@pytest.mark.parametrize(
    "factory, overrides",
    [
        (_answerable, {"key_excerpt": None}),
        (_answerable, {"expected_pages": [5, 3]}),
        (_answerable, {"candidate": None}),
        (_not_addressed, {"keywords": []}),
        (_not_addressed, {"expected_pages": [1, 1]}),
        (_comparative, {"candidate": "cand-a"}),
        (_comparative, {"note": None}),
    ],
)
def test_golden_item_rejects_inconsistent_fields(factory, overrides) -> None:
    with pytest.raises(ValidationError):
        factory(**overrides)


def test_contains_term_matches_word_prefixes_without_accents() -> None:
    text = normalize("Garantia de aposentadoria digna e vacinação nas escolas.")

    assert contains_term(text, "aposentad")
    assert contains_term(text, "Vacinação")
    assert not contains_term(normalize("Fortalecer a família"), "ia")


def test_is_toc_page_detects_dot_leaders() -> None:
    toc = normalize(
        "Saúde ............ 12\nEducação ............ 18\nSegurança pública ............ 25"
    )

    assert is_toc_page(toc)
    assert not is_toc_page(normalize("Vamos ampliar a rede de creches... e escolas."))


def test_validate_golden_set_accepts_consistent_items(pdf_pages, chunk_texts) -> None:
    items = [_answerable(), _not_addressed(), _comparative()]

    assert validate_golden_set(items, pdf_pages, chunk_texts, THEMES) == []


def test_validate_golden_set_reports_excerpt_outside_expected_pages(pdf_pages, chunk_texts) -> None:
    errors = validate_golden_set(
        [_answerable(expected_pages=[1, 1])], pdf_pages, chunk_texts, THEMES
    )

    assert errors == ["ans-001: key_excerpt not found on PDF pages (1, 1)"]


def test_validate_golden_set_reports_excerpt_missing_from_chunks(pdf_pages) -> None:
    errors = validate_golden_set([_answerable()], pdf_pages, {"cand-a": []}, THEMES)

    assert errors == ["ans-001: key_excerpt not found in any indexed chunk"]


def test_validate_golden_set_rejects_table_of_contents_pages(pdf_pages, chunk_texts) -> None:
    pdf_pages["cand-a"][1] += " " + normalize(
        "Saúde ........ 3 Educação ........ 8 Renda ........ 9"
    )

    errors = validate_golden_set([_answerable()], pdf_pages, chunk_texts, THEMES)

    assert errors == ["ans-001: expected_pages include a table-of-contents page"]


def test_validate_golden_set_reports_trap_keyword_in_candidate_plan(pdf_pages, chunk_texts) -> None:
    trap = _not_addressed(keywords=["saúde da família"], addressed_by=["cand-b"])

    errors = validate_golden_set([trap], pdf_pages, chunk_texts, THEMES)

    assert errors == ["na-001: keywords present in the candidate's plan: ['saúde da família']"]


def test_validate_golden_set_reports_unsupported_addressed_by(pdf_pages, chunk_texts) -> None:
    trap = _not_addressed(candidate="cand-b", addressed_by=["cand-a"])

    errors = validate_golden_set([trap], pdf_pages, chunk_texts, THEMES)

    assert "na-001: no keyword found in addressed_by plans: ['cand-a']" in errors


def test_validate_golden_set_requires_complete_comparative_list(pdf_pages, chunk_texts) -> None:
    errors = validate_golden_set(
        [_comparative(addressed_by=["cand-a"])], pdf_pages, chunk_texts, THEMES
    )

    assert errors == ["cmp-001: addressed_by ['cand-a'] != keyword matches ['cand-a', 'cand-b']"]


def test_validate_golden_set_reports_duplicate_ids_and_unknown_values(
    pdf_pages, chunk_texts
) -> None:
    items = [_answerable(), _answerable(theme="sports"), _not_addressed(candidate="cand-z")]

    errors = validate_golden_set(items, pdf_pages, chunk_texts, THEMES)

    assert "ans-001: duplicate id" in errors
    assert "ans-001: unknown theme 'sports'" in errors
    assert "na-001: unknown candidate 'cand-z'" in errors


def test_extract_page_texts_drops_shadow_lines(tmp_path: Path) -> None:
    path = tmp_path / "plan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        line = "Unificação das polícias sob uma estrutura civil"
        page.insert_text((72, 100), line)
        page.insert_text((72.4, 100.4), line)
        page.insert_text((72, 140), "Programa nacional de saúde mental")
        doc.save(path)

    assert extract_page_texts(path) == [
        normalize(
            "Unificação das polícias sob uma estrutura civil\nPrograma nacional de saúde mental"
        )
    ]

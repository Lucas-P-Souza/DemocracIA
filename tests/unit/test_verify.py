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


def test_excerpt_cannot_cut_a_prefix_hidden_by_soft_hyphen_or_markup() -> None:
    text = (
        "Defendemos a des\u00admilitarização das polícias estaduais e o fim do "
        "_sub_financiamento crônico do SUS."
    )

    assert _verified_span(text, "militarização das polícias estaduais") is None
    assert _verified_span(text, "financiamento crônico do SUS") is None
    assert _verified_span(text, "a desmilitarização das polícias estaduais") == (
        "a desmilitarização das polícias estaduais"
    )
    assert _verified_span(text, "o fim do subfinanciamento crônico do SUS") == (
        "o fim do subfinanciamento crônico do SUS"
    )


def test_returned_span_uses_the_same_punctuation_spacing_as_matching() -> None:
    text = (
        "Vamos destravar a **Ferrogrão** ; adotar o **trem de cargas** que ligará o "
        "Centro-Oeste aos portos do Arco Norte ( Miritituba ) ."
    )

    span = _verified_span(text, "destravar a Ferrogrão ; adotar o trem de cargas que ligará")
    tail = _verified_span(text, "Centro-Oeste aos portos do Arco Norte (Miritituba).")

    assert span == "destravar a Ferrogrão; adotar o trem de cargas que ligará"
    assert tail == "Centro-Oeste aos portos do Arco Norte (Miritituba)"
    assert _verified_span(text, span) == span


def test_excerpt_cannot_join_list_items_or_a_heading_with_its_body() -> None:
    text = (
        "## Saúde\n"
        "Ampliar o Mais Médicos nas regiões Norte e Nordeste.\n\n"
        "**Programa Agora Tem Especialistas**\n"
        "Reduzir o tempo de espera por consultas e exames especializados.\n\n"
        "- Ampliar o horário de funcionamento das UBS\n"
        "- Revogar a cobrança de taxas em hospitais universitários\n"
        "1. Contratar agentes comunitários de saúde\n"
        "2. Construir policlínicas regionais\n"
        "A cobertura vacinal — hoje abaixo da meta — será recuperada com busca ativa."
    )

    assert _verified_span(text, "Saúde Ampliar o Mais Médicos nas regiões Norte") is None
    assert (
        _verified_span(text, "Programa Agora Tem Especialistas Reduzir o tempo de espera") is None
    )
    assert _verified_span(text, "funcionamento das UBS - Revogar a cobrança de taxas") is None
    assert _verified_span(text, "agentes comunitários de saúde 2. Construir policlínicas") is None
    assert _verified_span(text, "Ampliar o Mais Médicos nas regiões Norte e Nordeste")
    assert _verified_span(text, "Reduzir o tempo de espera por consultas e exames")
    assert _verified_span(text, "- Revogar a cobrança de taxas em hospitais universitários")
    assert _verified_span(text, "2. Construir policlínicas regionais")
    assert _verified_span(text, "A cobertura vacinal — hoje abaixo da meta — será recuperada")

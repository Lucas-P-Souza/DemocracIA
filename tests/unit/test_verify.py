from democracia.generation.pipeline import (
    _is_cross_candidate_attribution,
    _statement_dedup_key,
    apply_guardrails,
)
from democracia.generation.verify import (
    filter_past_actions,
    filter_unsupported_numbers,
    filter_unsupported_statements,
    verify_answer,
)
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement


def _retrieved(chunk_id: str, text: str, candidate: str = "lula") -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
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


def _cited(text: str, *excerpts: str) -> Statement:
    return Statement(
        text=text,
        citations=[Citation(chunk_id="c1", literal_excerpt=excerpt) for excerpt in excerpts],
    )


def _numbers_kept(text: str, *excerpts: str) -> bool:
    return bool(filter_unsupported_numbers([_cited(text, *excerpts)])[0])


def _supported(text: str, *excerpts: str) -> bool:
    return bool(filter_unsupported_statements([_cited(text, *excerpts)])[0])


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


def test_numbers_must_appear_in_the_cited_excerpt_not_elsewhere_in_the_chunk() -> None:
    chunk = _retrieved(
        "c1",
        "Construir 500 novas creches em parceria com os municípios. "
        "Até 2028, ampliar o ensino integral para 40% das matrículas.",
    )
    excerpt = "Construir 500 novas creches em parceria com os municípios"
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            _cited("Lula propõe construir 500 novas creches com os municípios.", excerpt),
            _cited("Lula propõe construir 500 novas creches até 2028.", excerpt),
        ],
    )

    kept, discards = apply_guardrails(generated, [chunk], "lula", "creches", None, [])

    assert [s.text for s in kept] == ["Lula propõe construir 500 novas creches com os municípios."]
    assert discards["unsupported_number"] == 1


def test_spelled_out_quantities_compare_with_digits() -> None:
    assert _numbers_kept(
        "Lula propõe 1 milhão de moradias.", "construir um milhão de moradias populares"
    )
    assert not _numbers_kept(
        "Lula propõe um milhão de moradias.", "construir cem mil moradias populares"
    )
    assert _numbers_kept(
        "Lula propõe investir R$ 1 bilhão em saneamento.",
        "investimento de um bilhão de reais em saneamento básico",
    )
    assert _numbers_kept(
        "Lula propõe 600 novas escolas técnicas.", "seiscentas novas escolas técnicas"
    )
    assert not _numbers_kept(
        "Lula propõe 700 novas escolas técnicas.", "seiscentas novas escolas técnicas"
    )
    assert _numbers_kept(
        "Lula propõe 250 mil vagas no ensino técnico.",
        "duzentas e cinquenta mil vagas no ensino técnico",
    )
    assert _numbers_kept(
        "Lula propõe 2.500 bolsas de pós-graduação.",
        "dois mil e quinhentas bolsas de pós-graduação",
    )
    assert _numbers_kept(
        "Lula propõe 1,5 milhão de cisternas.", "um milhão e quinhentas mil cisternas no semiárido"
    )


def test_multipliers_halves_and_roman_numerals_are_quantities() -> None:
    assert _numbers_kept(
        "Lula propõe dobrar o orçamento da ciência.",
        "duplicar o orçamento da ciência e tecnologia",
    )
    assert not _numbers_kept(
        "Lula propõe triplicar o orçamento da ciência.",
        "duplicar o orçamento da ciência e tecnologia",
    )
    assert _numbers_kept(
        "Lula propõe reduzir em 50% a fila de cirurgias eletivas.",
        "reduzir pela metade a fila de cirurgias eletivas",
    )
    assert not _numbers_kept(
        "Lula propõe reduzir pela metade a fila de cirurgias eletivas.",
        "reduzir em 30% a fila de cirurgias eletivas",
    )
    assert _numbers_kept(
        "Lula propõe a fase 2 do Novo PAC.", "a fase II do Novo PAC priorizará obras paradas"
    )
    assert not _numbers_kept(
        "Lula propõe a fase 3 do Novo PAC.", "a fase II do Novo PAC priorizará obras paradas"
    )


def test_articles_and_acronyms_are_not_read_as_numbers() -> None:
    assert _numbers_kept(
        "Lula propõe criar um fundo nacional de segurança pública.",
        "criar fundo nacional de segurança pública",
    )
    assert _numbers_kept(
        "Lula propõe ampliar o MCMV para famílias de baixa renda.",
        "ampliar o Minha Casa, Minha Vida para famílias de baixa renda",
    )


def test_thousands_written_with_a_comma_are_not_decimals() -> None:
    assert _numbers_kept(
        "Lula propõe contratar 1.500 médicos.", "contratar 1,500 médicos para a atenção primária"
    )
    assert not _numbers_kept(
        "Lula propõe contratar 15 mil médicos.", "contratar 1,500 médicos para a atenção primária"
    )
    assert not _numbers_kept(
        "Lula propõe destinar 15% do PIB à saúde.", "destinar 1,5% do PIB à saúde pública"
    )


def test_bare_identifier_prefix_does_not_support_a_numbered_identifier() -> None:
    assert not _numbers_kept(
        "Lula propõe aprovar o PL 2630.", "aprovar o PL das Fake News e regular as plataformas"
    )
    assert not _numbers_kept(
        "Lula propõe aprovar a PEC-45.", "aprovar a PEC da reforma tributária sobre o consumo"
    )
    assert not _numbers_kept(
        "Lula propõe duplicar a BR-364.", "duplicar a BR que liga Rondônia ao Acre"
    )
    assert _numbers_kept(
        "Lula propõe aprovar o PL 2630.", "aprovar o PL 2630/2020 e regular as plataformas"
    )
    assert _numbers_kept(
        "Lula propõe reforçar a vigilância da COVID-19.",
        "reforçar a vigilância da Covid nas fronteiras",
    )


def test_identifier_separator_and_glyph_variants_stay_identifiers() -> None:
    excerpt = "duplicar a BR-364 entre Porto Velho e Rio Branco"
    variants = [
        "BR 364",
        "BR/364",
        "BR-364",
        "br364",
        "BR\N{NON-BREAKING HYPHEN}364",
        "\N{CYRILLIC CAPITAL LETTER VE}R-364",
    ]
    for variant in variants:
        assert _numbers_kept(f"Lula propõe duplicar a {variant}.", excerpt), variant

    assert _numbers_kept(
        "Lula propõe policiamento de fronteira com base na Lei Complementar nº 97/1999.",
        "com poder de polícia da LC nº 97/1999",
    )

    mileage = "duplicar 163 km da BR-364 entre Porto Velho e Rio Branco"
    assert not _numbers_kept("Lula propõe duplicar a BR 163.", mileage)
    assert not _numbers_kept("Lula propõe duplicar a BR\N{NON-BREAKING HYPHEN}163.", mileage)
    assert not _numbers_kept("Lula propõe duplicar a \N{CYRILLIC CAPITAL LETTER VE}R-163.", mileage)


def test_dedup_key_keeps_decimal_and_integer_figures_apart() -> None:
    assert _statement_dedup_key("Lula propõe destinar 1,5% do PIB à cultura.") != (
        _statement_dedup_key("Lula propõe destinar 15% do PIB à cultura.")
    )
    assert _statement_dedup_key("Lula propõe destinar 1,5% do PIB à cultura.") == (
        _statement_dedup_key("Lula defende destinar 1,5% do PIB à cultura")
    )


CANDIDATES_METADATA = [
    {"slug": "lula", "ballot_name": "Lula", "aliases": ["Lula", "Presidente Lula"]},
    {
        "slug": "flavio-bolsonaro",
        "ballot_name": "Flávio Bolsonaro",
        "aliases": ["Flávio Bolsonaro", "Bolsonaro"],
    },
    {"slug": "renan-santos", "ballot_name": "Renan Santos", "aliases": ["Renan", "Missão"]},
    {"slug": "zema", "ballot_name": "Romeu Zema", "aliases": ["Zema", "Romeu Zema"]},
]


def test_cross_attribution_finds_another_candidate_named_as_the_source() -> None:
    attributed = [
        "Lula: propõe ampliar o Bolsa Família para famílias com crianças.",
        "**Lula** propõe ampliar o Bolsa Família para famílias com crianças.",
        "- Presidente Lula defende ampliar o Bolsa Família.",
        "Segundo Lula, o Bolsa Família será ampliado para famílias com crianças.",
        "De acordo com Flávio Bolsonaro, o porte de armas será ampliado.",
        "Romeu Zema propõe privatizar os Correios, como Bolsonaro defende.",
        "A proposta de Bolsonaro prevê privatizar os Correios.",
    ]
    for text in attributed:
        assert _is_cross_candidate_attribution(text, "zema", CANDIDATES_METADATA), text


def test_cross_attribution_ignores_other_names_outside_an_attribution() -> None:
    faithful = [
        "Romeu Zema propõe privatizar os Correios.",
        "Romeu Zema propõe rever as desonerações concedidas no governo Lula.",
        "Romeu Zema propõe enviar tropas para a missão de paz da ONU no Haiti.",
        "Zema defende que a missão do Estado é garantir segurança pública.",
    ]
    for text in faithful:
        assert not _is_cross_candidate_attribution(text, "zema", CANDIDATES_METADATA), text


def test_statement_must_share_content_with_its_excerpt() -> None:
    excerpt = (
        "Ampliar o programa Farmácia Popular com distribuição gratuita de medicamentos "
        "para hipertensão e diabetes"
    )

    assert not _supported("Lula propõe privatizar a Petrobras e vender a Eletrobras.", excerpt)
    assert not _supported("Lula propõe criar um imposto sobre grandes fortunas.", excerpt)
    assert _supported(
        "Lula propõe ampliar o Farmácia Popular com remédios gratuitos para hipertensão.",
        excerpt,
    )
    assert _supported(
        "Lula se compromete com a ampliação da distribuição gratuita de medicamentos.", excerpt
    )


def test_statement_support_accepts_acronyms_for_spelled_out_names() -> None:
    assert _supported(
        "Lula propõe construir novas UBS integradas.",
        "construir vinte novas Unidades Básicas de Saúde integradas",
    )
    assert _supported(
        "Lula propõe ampliar o horário das Unidades Básicas de Saúde.",
        "ampliar o horário de funcionamento das UBS",
    )


def test_statement_cannot_negate_what_the_excerpt_affirms() -> None:
    excerpt = "Vamos privatizar os Correios e a Empresa Brasil de Comunicação"

    assert not _supported("Lula propõe não privatizar os Correios.", excerpt)
    assert not _supported("Lula rejeita a privatização dos Correios.", excerpt)
    assert _supported("Lula propõe privatizar os Correios.", excerpt)


def test_statement_cannot_affirm_what_the_excerpt_negates() -> None:
    no_tax = "Não vamos aumentar impostos sobre a classe média"
    against = "Somos contra a privatização da Petrobras e do Banco do Brasil"

    assert not _supported("Lula propõe aumentar impostos sobre a classe média.", no_tax)
    assert not _supported("Lula propõe a privatização da Petrobras.", against)
    assert _supported("Lula se compromete a não aumentar impostos sobre a classe média.", no_tax)
    assert _supported("Lula rejeita aumentar impostos sobre a classe média.", no_tax)
    assert _supported("Lula rejeita a privatização da Petrobras.", against)


def test_negation_guard_keeps_faithful_paraphrases() -> None:
    assert _supported(
        "Lula propõe combater a fome com o fortalecimento da agricultura familiar.",
        "luta contra a fome com o fortalecimento da agricultura familiar",
    )
    assert _supported(
        "Lula propõe ampliar a pós-graduação nas regiões menos atendidas.",
        "ampliação da pós-graduação nas regiões pouco ou não atendidas",
    )
    assert _supported(
        "Lula propõe ampliar e qualificar as vagas em creches.",
        "não só ampliar, mas também qualificar as vagas em creches",
    )


def test_statement_cannot_swap_a_policy_verb_for_its_opposite() -> None:
    excerpt = "ampliar o acesso ao crédito rural e reduzir os juros do Pronaf"

    assert not _supported("Lula propõe reduzir o acesso ao crédito rural.", excerpt)
    assert not _supported("Lula propõe aumentar os juros do Pronaf.", excerpt)
    assert not _supported(
        "Lula propõe manter a reforma trabalhista.", "revogar a reforma trabalhista de 2017"
    )
    assert _supported("Lula propõe ampliar o acesso ao crédito rural.", excerpt)
    assert _supported("Lula propõe a redução dos juros do Pronaf.", excerpt)


def test_guardrails_report_statements_their_excerpt_does_not_back() -> None:
    text = "Ampliar o programa Farmácia Popular com distribuição gratuita de medicamentos."
    excerpt = "Ampliar o programa Farmácia Popular com distribuição gratuita de medicamentos"
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            _cited("Lula propõe ampliar o Farmácia Popular com medicamentos gratuitos.", excerpt),
            _cited("Lula propõe reduzir o programa Farmácia Popular.", excerpt),
        ],
    )

    kept, discards = apply_guardrails(
        generated, [_retrieved("c1", text)], "lula", "saúde", None, []
    )

    assert len(kept) == 1
    assert discards["unsupported_statement"] == 1


def _past_action(excerpt: str) -> bool:
    statement = _cited("Lula propõe ampliar o Bolsa Família.", excerpt)
    return filter_past_actions([statement])[1] == 1


def test_past_action_filter_reads_beyond_the_first_word() -> None:
    records = [
        "Em 2023, recriamos e expandimos o Bolsa Família para 21 milhões de famílias",
        "O Bolsa Família foi recriado e ampliado em 2023",
        "Nos últimos quatro anos, o governo ampliou o Farmácia Popular",
        "Já entregamos mais de um milhão de moradias do Minha Casa, Minha Vida",
        "Reconstruímos o Mais Médicos com 28 mil profissionais",
        "O programa Pé-de-Meia beneficiou quatro milhões de estudantes",
    ]
    for excerpt in records:
        assert _past_action(excerpt), excerpt


def test_past_action_filter_keeps_commitments_that_mention_the_past() -> None:
    commitments = [
        "Vamos ampliar o Bolsa Família, que recriamos em 2023",
        "Ampliar o Farmácia Popular, que foi expandido em 2023",
        "Manteremos o Bolsa Família e o que construímos até aqui",
        "Defendemos a ampliação do Bolsa Família para famílias com crianças",
        "O programa será ampliado para famílias com crianças pequenas",
        "Garantimos o direito à moradia digna para todas as famílias",
        "Continuaremos a investir na ampliação das creches que entregamos",
    ]
    for excerpt in commitments:
        assert not _past_action(excerpt), excerpt


def test_citations_to_another_candidates_chunk_are_rejected() -> None:
    retrieved = [
        _retrieved("c1", "Vamos privatizar os Correios e a Empresa Brasil de Comunicação.", "zema"),
        _retrieved("c2", "Vamos fortalecer os Correios como empresa pública estratégica.", "lula"),
    ]
    statement = Statement(
        text="Lula propõe privatizar os Correios.",
        citations=[
            Citation(chunk_id="c1", literal_excerpt="Vamos privatizar os Correios e a Empresa"),
            Citation(chunk_id="c2", literal_excerpt="Vamos fortalecer os Correios como empresa"),
        ],
    )
    generated = GeneratedAnswer(no_base=False, statements=[statement])

    verified, discarded = verify_answer(generated, retrieved, candidate="lula")
    assert discarded == 0
    assert verified[0].candidate == "lula"
    assert [c.chunk_id for c in verified[0].citations] == ["c2"]

    only_other = GeneratedAnswer(
        no_base=False,
        statements=[statement.model_copy(update={"citations": statement.citations[:1]})],
    )
    assert verify_answer(only_other, retrieved, candidate="lula") == ([], 1)


def test_statement_candidate_is_kept_when_citations_disagree() -> None:
    retrieved = [
        _retrieved("c1", "Vamos privatizar os Correios e a Empresa Brasil de Comunicação.", "zema"),
        _retrieved("c2", "Vamos fortalecer os Correios como empresa pública estratégica.", "lula"),
    ]
    statement = Statement(
        candidate="lula",
        text="Lula propõe fortalecer os Correios.",
        citations=[
            Citation(chunk_id="c1", literal_excerpt="Vamos privatizar os Correios e a Empresa"),
            Citation(chunk_id="c2", literal_excerpt="Vamos fortalecer os Correios como empresa"),
        ],
    )

    verified, _ = verify_answer(GeneratedAnswer(no_base=False, statements=[statement]), retrieved)

    assert verified[0].candidate == "lula"
    assert [c.chunk_id for c in verified[0].citations] == ["c2"]


def test_past_action_filter_drops_statements_without_citations() -> None:
    kept, discarded = filter_past_actions(
        [Statement(text="Lula propõe ampliar o SUS.", citations=[])]
    )

    assert kept == []
    assert discarded == 1


def test_overlong_digit_strings_are_not_rounded_into_matching_figures() -> None:
    excerpt = "fundo de R$ " + "9" * 39 + "8 para saneamento básico"

    assert not _numbers_kept("Lula propõe um fundo de R$ " + "9" * 40 + ".", excerpt)
    assert _numbers_kept(
        "Lula propõe um fundo de R$ 1.234.567.890.123 para saneamento.",
        "fundo de R$ 1.234.567.890.123 para saneamento básico",
    )
    assert not _numbers_kept(
        "Lula propõe um fundo de R$ 1.234.567.890.124 para saneamento.",
        "fundo de R$ 1.234.567.890.123 para saneamento básico",
    )


def test_excerpt_cannot_join_lettered_or_roman_list_items() -> None:
    text = (
        "Diretrizes para a educação básica\n"
        "a) universalizar a creche para crianças de 0 a 3 anos;\n"
        "b) fechar escolas rurais com baixa matrícula;\n"
        "i. expandir o ensino técnico integrado\n"
        "ii. revogar o novo ensino médio\n"
    )

    assert _verified_span(text, "crianças de 0 a 3 anos; b) fechar escolas rurais") is None
    assert _verified_span(text, "crianças de 0 a 3 anos; fechar escolas rurais") is None
    assert _verified_span(text, "o ensino técnico integrado ii. revogar o novo") is None
    assert _verified_span(text, "a) universalizar a creche para crianças de 0 a 3 anos")
    assert _verified_span(text, "fechar escolas rurais com baixa matrícula")
    assert _verified_span(text, "ii. revogar o novo ensino médio")


def test_excerpt_cannot_cut_space_grouped_numbers_or_ranges() -> None:
    text = (
        "Serão criadas 1 500 000 vagas em creches municipais e o orçamento terá "
        "R$ 2 000 por aluno. Reduzir em 30%-40% a fila de cirurgias eletivas."
    )

    assert _verified_span(text, "500 000 vagas em creches municipais") is None
    assert _verified_span(text, "000 vagas em creches municipais") is None
    assert _verified_span(text, "000 por aluno. Reduzir em 30%") is None
    assert _verified_span(text, "40% a fila de cirurgias eletivas") is None
    assert _verified_span(text, "Serão criadas 1 500 000 vagas em creches municipais")
    assert _verified_span(text, "Reduzir em 30%-40% a fila de cirurgias eletivas")


def test_excerpt_cannot_leave_out_the_negation_that_governs_it() -> None:
    cases = [
        (
            "Não vamos privatizar a Petrobras, o Banco do Brasil nem a Caixa Econômica Federal.",
            [
                "privatizar a Petrobras, o Banco do Brasil nem a Caixa",
                "o Banco do Brasil nem a Caixa Econômica Federal",
                "a Caixa Econômica Federal",
            ],
        ),
        (
            "Somos contra a reforma administrativa que precariza o serviço público.",
            ["reforma administrativa que precariza o serviço público"],
        ),
        (
            "O governo não vai aumentar a idade mínima da aposentadoria rural.",
            ["aumentar a idade mínima da aposentadoria rural"],
        ),
        (
            "Rejeitamos a cobrança de mensalidades nas universidades públicas federais.",
            ["a cobrança de mensalidades nas universidades públicas federais"],
        ),
        (
            "Não vamos, em hipótese alguma, permitir a privatização da Eletrobras.",
            ["permitir a privatização da Eletrobras"],
        ),
        (
            "Somos contrários a qualquer forma de privatização da Sabesp e da Cedae.",
            ["privatização da Sabesp e da Cedae"],
        ),
        (
            "Fim da escala 6x1 sem redução salarial para os trabalhadores.",
            ["redução salarial para os trabalhadores"],
        ),
        (
            "• Ampliar a educação em tempo integral • Não reduzir o piso salarial dos professores",
            ["reduzir o piso salarial dos professores"],
        ),
    ]
    for text, excerpts in cases:
        for excerpt in excerpts:
            assert _verified_span(text, excerpt) is None, excerpt


def test_excerpt_may_start_after_a_negation_that_does_not_govern_it() -> None:
    cases = [
        (
            "O governo não vai aumentar impostos sobre a classe média e vai taxar grandes "
            "fortunas e dividendos.",
            "vai taxar grandes fortunas e dividendos",
        ),
        (
            "Não vamos privatizar a Petrobras, vamos fortalecer a empresa como indutora do "
            "desenvolvimento.",
            "vamos fortalecer a empresa como indutora do desenvolvimento",
        ),
        (
            "Na luta contra a fome com o fortalecimento da agricultura familiar e do PAA.",
            "o fortalecimento da agricultura familiar e do PAA",
        ),
        (
            "Não podemos aceitar que o Brasil continue desigual. Vamos taxar os super-ricos.",
            "Vamos taxar os super-ricos",
        ),
        (
            "Não só ampliar, mas também qualificar as vagas em creches públicas.",
            "qualificar as vagas em creches públicas",
        ),
        (
            "Não vamos privatizar a Petrobras, o Banco do Brasil nem a Caixa Econômica Federal.",
            "Não vamos privatizar a Petrobras, o Banco do Brasil",
        ),
        (
            "Enquanto o reassentamento não se concretiza no prazo, nosso governo vai garantir "
            "água e esgoto às famílias.",
            "nosso governo vai garantir água e esgoto às famílias",
        ),
    ]
    for text, excerpt in cases:
        assert _verified_span(text, excerpt), excerpt


def test_negating_the_opening_verb_negates_the_statement() -> None:
    excerpt = "Vamos privatizar os Correios e a Empresa Brasil de Comunicação"

    assert not _supported(
        "Lula não propõe privatizar os Correios e a Empresa Brasil de Comunicação.", excerpt
    )
    assert not _supported("Lula nunca defende privatizar os Correios e a EBC.", excerpt)
    assert not _supported("Lula não é favorável a privatizar os Correios e a EBC.", excerpt)
    assert _supported("Lula propõe privatizar os Correios e a EBC.", excerpt)
    assert _supported("Lula propõe desestatizar os Correios e a EBC.", excerpt)


def test_negation_reaches_past_fillers_auxiliaries_and_negative_determiners() -> None:
    negated = [
        (
            "Não haverá qualquer aumento de impostos para a classe média",
            "Lula propõe aumento de impostos para a classe média.",
        ),
        (
            "Não admitiremos nenhuma privatização de empresas estratégicas como a Petrobras",
            "Lula propõe a privatização de empresas estratégicas como a Petrobras.",
        ),
        (
            "O nosso governo não pretende privatizar os Correios",
            "Lula pretende privatizar os Correios.",
        ),
        (
            "Não é nossa intenção privatizar os Correios ou a Eletrobras",
            "Lula pretende privatizar os Correios e a Eletrobras.",
        ),
        (
            "Nenhuma empresa pública estratégica será privatizada em nosso governo",
            "Lula propõe privatizar empresas públicas estratégicas.",
        ),
        (
            "Somos contrários à privatização dos Correios e da Eletrobras",
            "Lula propõe a privatização dos Correios e da Eletrobras.",
        ),
        (
            "Não vamos, em hipótese alguma, permitir a privatização da Eletrobras",
            "Lula propõe a privatização da Eletrobras.",
        ),
        (
            "Somos contra qualquer forma de privatização da Sabesp e da Cedae",
            "Lula propõe a privatização da Sabesp e da Cedae.",
        ),
        (
            "Não haverá aumento da idade mínima para aposentadoria dos trabalhadores rurais",
            "Lula propõe elevar a idade mínima de aposentadoria rural.",
        ),
        (
            "Não vamos privatizar a Petrobras, o Banco do Brasil nem a Caixa Econômica Federal",
            "Lula defende a desestatização da Caixa Econômica Federal.",
        ),
        (
            "Vamos ampliar o investimento público em saneamento básico no Norte e Nordeste",
            "Lula propõe manter o saneamento básico do Norte e Nordeste sem investimento público.",
        ),
    ]
    for excerpt, statement in negated:
        assert not _supported(statement, excerpt), statement


def test_coordinated_nem_continues_the_negation_instead_of_flipping_it() -> None:
    state_banks = (
        "Não vamos privatizar a Petrobras, o Banco do Brasil nem a Caixa Econômica Federal"
    )
    faithful = [
        (
            state_banks,
            "Lula se compromete a não privatizar a Petrobras, o Banco do Brasil e a Caixa.",
        ),
        (state_banks, "Lula é contra a privatização da Petrobras, do Banco do Brasil e da Caixa."),
        (state_banks, "Lula se opõe à privatização da Petrobras e do Banco do Brasil."),
        (
            state_banks,
            "Lula defende manter a Petrobras, o Banco do Brasil e a Caixa sob controle público, "
            "sem privatizar.",
        ),
        (
            "A reforma não vai retirar direitos dos trabalhadores nem dos aposentados",
            "Lula se compromete a não retirar direitos dos trabalhadores e dos aposentados.",
        ),
        (
            "Não aceitaremos cortes na educação nem na saúde pública",
            "Lula se compromete a não aceitar cortes na educação e na saúde pública.",
        ),
        (
            "Não aceitaremos cortes na educação nem na saúde pública",
            "Lula se compromete a não cortar recursos da educação nem da saúde pública.",
        ),
    ]
    for excerpt, statement in faithful:
        assert _supported(statement, excerpt), statement


def test_negation_guard_keeps_restrictions_and_unrelated_clauses() -> None:
    faithful = [
        (
            "Revogar a reforma trabalhista e não permitir a terceirização irrestrita",
            "Lula propõe revogar a reforma trabalhista e limitar a terceirização.",
        ),
        (
            "Não haverá aumento de impostos sobre a cesta básica",
            "Lula propõe manter a cesta básica sem aumento de impostos.",
        ),
        (
            "Não haverá aumento de impostos sobre a cesta básica",
            "Lula se opõe ao aumento de impostos sobre a cesta básica.",
        ),
        (
            "O governo não vai aumentar impostos sobre a classe média e vai ampliar o "
            "investimento em saúde",
            "Lula propõe ampliar o investimento em saúde.",
        ),
        (
            "Nenhuma família ficará sem moradia digna no nosso governo",
            "Lula propõe garantir moradia digna às famílias.",
        ),
        (
            "Fim da escala 6x1 sem redução salarial para os trabalhadores",
            "Lula propõe o fim da escala 6x1 sem redução de salários.",
        ),
    ]
    for excerpt, statement in faithful:
        assert _supported(statement, excerpt), statement
    assert not _supported(
        "Lula propõe o fim da escala 6x1 com redução salarial.",
        "Fim da escala 6x1 sem redução salarial para os trabalhadores",
    )


def test_negation_in_a_previous_paragraph_or_aside_does_not_govern_the_excerpt() -> None:
    text = (
        "_Remédio que nunca vai faltar nas farmácias populares_\n\n"
        "A fila do SUS vai zerar com tecnologia no controle de estoque. "
        "Não é só usar tecnologia como ferramenta pontual — é investir em tecnologia dentro "
        "da sala de aula."
    )

    assert _verified_span(text, "A fila do SUS vai zerar com tecnologia")
    assert _verified_span(text, "investir em tecnologia dentro da sala de aula")


def test_statement_cannot_end_restrict_or_freeze_what_the_excerpt_expands() -> None:
    excerpt = "Vamos ampliar o Programa Farmácia Popular para todos os municípios brasileiros"
    for verb in (
        "encerrar",
        "descontinuar",
        "acabar com",
        "extinguir",
        "eliminar",
        "restringir",
        "suspender",
        "enxugar",
        "congelar",
        "limitar",
    ):
        statement = f"Lula propõe {verb} o Programa Farmácia Popular nos municípios brasileiros."
        assert not _supported(statement, excerpt), verb

    assert not _supported(
        "Lula propõe o fim da gratuidade do ensino superior nas universidades federais.",
        "Vamos garantir a gratuidade do ensino superior nas universidades federais",
    )
    assert not _supported(
        "Lula propõe fortalecer o teto de gastos e criar uma nova regra fiscal.",
        "Vamos revogar o teto de gastos e criar uma nova regra fiscal",
    )


def test_statement_cannot_soften_privatize_or_speed_up_against_the_excerpt() -> None:
    state_oil = (
        "Defendemos a Petrobras 100% estatal, com a redução do ritmo da exploração do petróleo"
    )

    assert not _supported("Edmilson Costa defende privatizar a Petrobras.", state_oil)
    assert not _supported(
        "Edmilson Costa defende acelerar o ritmo da exploração do petróleo.", state_oil
    )
    assert not _supported(
        "Flávio Bolsonaro propõe abrandar a lei para agressores de mulheres.",
        "Vamos endurecer a lei e obrigar agressores de mulheres a cumprir integralmente suas penas",
    )
    assert _supported("Edmilson Costa defende a Petrobras 100% estatal.", state_oil)
    assert _supported(
        "Edmilson Costa defende reduzir o ritmo da exploração do petróleo.", state_oil
    )


def test_opposite_action_check_keeps_eradication_paraphrases() -> None:
    faithful = [
        (
            "Combater a fome e a insegurança alimentar com o fortalecimento do PAA e da merenda "
            "escolar",
            "Lula propõe acabar com a fome por meio do PAA e da merenda escolar.",
        ),
        (
            "Defendemos o fim da escala 6x1, sem redução de salários",
            "Lula propõe acabar com a escala 6x1 sem reduzir salários.",
        ),
        (
            "Ampliar a fiscalização para eliminar o trabalho escravo nas cadeias produtivas",
            "Lula propõe eliminar o trabalho escravo com mais fiscalização.",
        ),
        (
            "Vamos garantir o fim do desmatamento ilegal na Amazônia até 2030",
            "Lula propõe acabar com o desmatamento ilegal na Amazônia.",
        ),
        (
            "Ampliar o crédito do Pronaf e reduzir a burocracia para pequenos produtores",
            "Lula propõe reduzir a burocracia e ampliar o crédito do Pronaf.",
        ),
    ]
    for excerpt, statement in faithful:
        assert _supported(statement, excerpt), statement


def test_statement_names_places_and_drastic_actions_must_be_in_the_excerpt() -> None:
    sanitation = (
        "Vamos ampliar o investimento público em saneamento básico nas regiões Norte e Nordeste"
    )
    health = (
        "Vamos fortalecer o Sistema Único de Saúde, com ampliação das equipes de Saúde da Família"
    )

    assert not _supported(
        "Lula propõe ampliar o investimento público em segurança nas regiões Sul e Sudeste.",
        sanitation,
    )
    assert not _supported("Lula propõe fortalecer o Exército.", health)
    assert not _supported(
        "Lula propõe fortalecer o Sistema Único de Saúde e privatizar hospitais universitários.",
        health,
    )
    assert _supported(
        "Lula propõe aumentar os investimentos públicos em saneamento no Norte e no Nordeste.",
        sanitation,
    )
    assert _supported("Lula propõe fortalecer o SUS e ampliar as equipes da ESF.", health)
    assert _supported(
        "Lula propõe fortalecer o Sistema Único de Saúde ampliando o Mais Médicos no Brasil.",
        "O SUS será fortalecido com a ampliação do Mais Médicos para os municípios mais pobres",
    )
    assert _supported(
        "Lula propõe apoiar famílias que cuidam de idosos e de PcD.",
        "apoio às famílias que cuidam de idosos e pessoas com deficiência",
    )
    assert _supported(
        "Lula propõe o fim do teto de gastos e a criação de uma nova regra fiscal.",
        "Vamos revogar o teto de gastos e criar uma nova regra fiscal",
    )
    assert _supported(
        "Lula propõe proibir o garimpo ilegal em terras indígenas, com ação da PF e do Ibama.",
        "Combater o garimpo ilegal em terras indígenas com a Polícia Federal e o Ibama",
    )


def test_only_written_acronyms_expand_and_empty_claims_are_unsupported() -> None:
    assert not _supported(
        "Lula propõe ampliar o programa de apoio rural agrícola.",
        "ampliar o atendimento para famílias rurais",
    )
    assert not _supported("Lula propõe isso.", "ampliar o atendimento para famílias rurais")


def test_candidate_name_inside_the_statement_is_not_required_in_the_excerpt() -> None:
    statement = Statement(
        candidate="renan-santos",
        text="O plano de Renan Santos prevê a criação do Cadastro Fundiário Unificado.",
        citations=[
            Citation(chunk_id="c1", literal_excerpt="criação do Cadastro Fundiário Unificado")
        ],
    )

    assert filter_unsupported_statements([statement])[0]


def test_halves_percent_words_and_digit_groups_match_their_numeric_forms() -> None:
    prison = "vamos criar meio milhão de novas vagas no sistema prisional em 4 anos"
    housing = "construir 1.500.000 moradias populares pelo Minha Casa, Minha Vida até 2030"
    education = "destinar 3,5% do PIB à educação básica"

    assert _numbers_kept("Lula propõe criar 500 mil vagas no sistema prisional em 4 anos.", prison)
    assert _numbers_kept("Lula propõe criar meio milhão de vagas prisionais em 4 anos.", prison)
    assert _numbers_kept("Lula propõe um milhão e meio de moradias até 2030.", housing)
    assert _numbers_kept("Lula propõe 1 500 000 moradias até 2030.", housing)
    assert _numbers_kept(
        "Lula propõe 1,5 milhão de moradias até 2030.",
        "construir 1 500 000 moradias populares até 2030",
    )
    assert _numbers_kept("Lula propõe destinar 3,5 por cento do PIB à educação.", education)
    assert _numbers_kept("Lula propõe destinar três e meio por cento do PIB.", education)
    assert _numbers_kept(
        "Lula propõe reajuste de 5% ao ano para os servidores.",
        "reajuste de 5 por cento ao ano para os servidores da educação",
    )


def test_halves_thirds_percent_words_and_vague_magnitudes_are_not_free() -> None:
    cameras = "com mais de 1 milhão de novas câmeras espalhadas por todo o país"
    housing = "construir 1.500.000 moradias populares pelo Minha Casa, Minha Vida até 2030"
    education = "destinar 3,5% do PIB à educação básica"

    assert not _numbers_kept("Lula propõe meio milhão de novas câmeras.", cameras)
    assert not _numbers_kept("Lula propõe um milhão e meio de novas câmeras.", cameras)
    assert not _numbers_kept(
        "Lula propõe reajuste de 100% ao ano.", "reajuste de 5 por cento ao ano"
    )
    assert not _numbers_kept("Lula propõe destinar um terço do PIB à educação.", education)
    assert not _numbers_kept("Lula propõe quadruplicar o percentual do PIB.", education)
    assert not _numbers_kept(
        "Lula propõe destinar 3,5 pontos percentuais a mais do PIB à educação.", education
    )
    for vague in ("milhares", "dezenas de milhares", "centenas de milhares"):
        assert not _numbers_kept(f"Lula propõe construir {vague} de moradias.", housing), vague
    assert _numbers_kept(
        "Lula propõe atender milhões de famílias.", "atender 21 milhões de famílias"
    )
    assert _numbers_kept(
        "Lula propõe destinar um terço do orçamento à atenção básica.",
        "destinar 33% do orçamento à atenção básica",
    )


def test_spaced_and_spelled_identifiers_match_and_legal_acts_are_identifiers() -> None:
    assert _numbers_kept("Lula propõe sediar a COP30 em Belém.", "sediar a COP 30 em Belém")
    assert _numbers_kept("Lula propõe sediar a COP-30 em Belém.", "sediar a COP 30 em Belém")
    assert _numbers_kept("Lula propõe sediar a COP 30 em Belém.", "Sediar a COP30 em Belém")
    assert _numbers_kept(
        "Lula propõe acabar com a escala seis por um.", "Defendemos o fim da escala 6x1"
    )
    assert _numbers_kept(
        "Lula propõe regulamentar a Lei nº 14.133.", "Regulamentar a Lei 14.133 de licitações"
    )
    assert not _numbers_kept(
        "Lula propõe regulamentar o Decreto 14.133.", "Regulamentar a Lei 14.133 de licitações"
    )
    assert not _numbers_kept(
        "Lula propõe revogar a Portaria 2.436.", "revogar a Resolução 2.436 do Ministério"
    )


def test_a_figure_cannot_be_borrowed_from_an_unrelated_excerpt() -> None:
    excerpts = (
        "Ampliar o Pé-de-Meia para 4 milhões de estudantes",
        "Construir 2 mil escolas de tempo integral",
    )

    assert not _numbers_kept("Lula propõe ampliar o Pé-de-Meia para 2 mil estudantes.", *excerpts)
    assert _numbers_kept(
        "Lula propõe ampliar o Pé-de-Meia para 4 milhões de estudantes e construir 2 mil "
        "escolas de tempo integral.",
        *excerpts,
    )


ATTRIBUTION_METADATA = [
    {
        "slug": "lula",
        "name": "Luiz Inácio Lula da Silva",
        "ballot_name": "Lula",
        "aliases": ["Lula", "Luiz Inácio", "Presidente Lula"],
    },
    {
        "slug": "flavio-bolsonaro",
        "name": "Flávio Nantes Bolsonaro",
        "ballot_name": "Flávio Bolsonaro",
        "aliases": ["Flávio Bolsonaro", "Flávio", "Bolsonaro"],
    },
    {"slug": "zema", "name": "Romeu Zema Neto", "ballot_name": "Romeu Zema", "aliases": ["Zema"]},
    {
        "slug": "ronaldo-caiado",
        "name": "Ronaldo Ramos Caiado",
        "ballot_name": "Ronaldo Caiado",
        "aliases": ["Caiado", "Governador Caiado"],
    },
    {
        "slug": "renan-santos",
        "name": "Renan Antônio Ferreira dos Santos",
        "ballot_name": "Renan Santos",
        "aliases": ["Renan Santos", "Renan", "Missão"],
    },
    {
        "slug": "pablo-marcal",
        "name": "Pablo Henrique Costa Marçal",
        "ballot_name": "Pablo Marçal",
        "aliases": ["Marçal", "Pablo"],
    },
]


def test_cross_attribution_finds_comparisons_quotes_and_disguised_names() -> None:
    attributed = [
        "Lula propõe, assim como Caiado, ampliar o policiamento nas fronteiras.",
        "Lula propõe a privatização da Cemig, tal como defendido por Zema.",
        "Lula propõe a privatização da Cemig. Para Zema, a medida reduz tarifas.",
        "Lula propõe a mesma medida que Zema já propôs para a Cemig.",
        "Lula propõe a medida que Zema prometeu em Minas Gerais.",
        "Lula propõe adotar a proposta do candidato Zema para a Cemig.",
        "Lula propõe adotar a ideia de Zema de privatizar a Cemig.",
        "Lula propõe o que Zema, do Novo, defende para a Cemig.",
        "Lula propõe ampliar o policiamento, e o governador Caiado também propõe o mesmo.",
        "Lula propõe o que a Missão defende para a segurança pública.",
        "\N{GREEK CAPITAL LETTER ZETA}ema propõe privatizar a Cemig.",
        "Ze​ma propõe privatizar a Cemig.",
    ]
    for text in attributed:
        assert _is_cross_candidate_attribution(text, "lula", ATTRIBUTION_METADATA), text


def test_cross_attribution_ignores_common_words_and_other_people_sharing_a_name() -> None:
    faithful = [
        "Lula propõe fortalecer o Itamaraty, segundo a missão diplomática do país.",
        "Lula propõe um plano de missão espacial brasileira com a Agência Espacial.",
        "Lula propõe a Missão Antártica, cuja missão prevê novas bases de pesquisa.",
        "Lula propõe, conforme Flávio Dino, fortalecer a Polícia Federal.",
        "Lula defende a proposta de Renan Calheiros para o pacto federativo.",
        "Lula propõe ampliar as bibliotecas públicas, segundo Pablo Neruda essenciais.",
        "Lula propõe revogar decretos de armas do governo Bolsonaro.",
        "Presidente Lula propõe ampliar o Bolsa Família.",
    ]
    for text in faithful:
        assert not _is_cross_candidate_attribution(text, "lula", ATTRIBUTION_METADATA), text


def test_trailing_future_clause_does_not_clear_a_completed_action() -> None:
    records = [
        "Criamos o Desenrola Brasil, que bateu a meta de renegociar 15 milhões de dívidas",
        "Retomamos o Minha Casa, Minha Vida, que vai beneficiar 2 milhões de famílias",
        "Criamos o Pé-de-Meia, que irá atender estudantes de baixa renda",
        "Fizemos as propostas de reforma tributária aprovadas pelo Congresso em 2023",
        "Retomar o crescimento: em 2023 ampliamos o investimento público",
        "Tiramos o Brasil do Mapa da Fome da ONU em 2025",
        "Conseguimos zerar a fila do INSS no primeiro semestre de 2024",
        "Foram entregues 1 milhão de moradias do Minha Casa, Minha Vida",
        "O programa Desenrola já está em vigor e atendeu 15 milhões de pessoas",
        "O presidente sancionou a lei de igualdade salarial entre homens e mulheres",
    ]
    for excerpt in records:
        assert _past_action(excerpt), excerpt


def test_past_action_filter_keeps_a_diagnosis_followed_by_a_commitment() -> None:
    commitments = [
        "O SUS foi criado em 1988 e precisa ser fortalecido com mais recursos",
        "O teto de gastos foi revogado e deve ser substituído por uma nova regra fiscal",
        "A reforma trabalhista aprovada em 2017 retirou direitos e precisa ser revista",
        "O Bolsa Família foi desmontado pelo governo anterior e deve ser reconstruído",
        "O governo anterior cortou verbas da educação; é preciso recompor o orçamento",
        "Recriamos o Mais Médicos e vamos ampliá-lo para todo o país",
        "Em 2023 retomamos o Farmácia Popular. Agora vamos levá-lo a todos os municípios",
    ]
    for excerpt in commitments:
        assert not _past_action(excerpt), excerpt

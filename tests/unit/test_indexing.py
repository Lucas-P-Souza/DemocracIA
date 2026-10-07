from democracia.indexing.bm25 import build_bm25_index, query_bm25, tokenize


def test_tokenize_removes_accents_and_lowercases() -> None:
    text = "Educação, Saúde Pública e Inovação Tecnológica"
    assert tokenize(text) == ["educacao", "saude", "publica", "inovacao", "tecnologica"]


def test_tokenize_filters_portuguese_stopwords() -> None:
    text = "O plano de governo para o estado com ele e ela"
    assert tokenize(text) == ["plano", "governo", "estado"]


def test_tokenize_filters_short_tokens() -> None:
    text = "lei a b c 1 x sustentabilidade"
    assert tokenize(text) == ["lei", "sustentabilidade"]


def test_tokenize_handles_linebreaks_and_hyphenation() -> None:
    text = "Proposta para o desen-\nvolvimento tecno-\nlógico sustentável."
    assert tokenize(text) == ["proposta", "desenvolvimento", "tecnologico", "sustentavel"]


def test_tokenize_empty_and_whitespace() -> None:
    assert tokenize("") == []
    assert tokenize("   \t\n  ") == []
    assert tokenize("... ,,, !!! ??? ---") == []


def test_build_bm25_index_and_query(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )

    chunks = [
        {"id": "c1", "text": "Proposta de modernização das escolas públicas municipais."},
        {"id": "c2", "text": "Investimentos na saúde preventiva e infraestrutura hospitalar."},
        {"id": "c3", "text": "Segurança cidadã e combate ao crime organizado no estado."},
    ]
    candidate = "candidate_alpha"

    build_bm25_index(chunks, candidate)

    index_file = tmp_path / "index" / f"bm25_{candidate}.pkl"
    assert index_file.exists()

    results_edu = query_bm25("escolas públicas", candidate=candidate, k=5)
    assert len(results_edu) > 0
    assert results_edu[0]["id"] == "c1"
    assert results_edu[0]["score"] > 0

    results_health = query_bm25("saúde hospitalar", candidate=candidate, k=5)
    assert len(results_health) > 0
    assert results_health[0]["id"] == "c2"
    assert results_health[0]["score"] > 0


def test_query_bm25_nonexistent_index(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )
    assert query_bm25("qualquer consulta", candidate="nonexistent_candidate") == []


def test_query_bm25_no_matches(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )

    chunks = [{"id": "c1", "text": "Educação básica e transporte público."}]
    build_bm25_index(chunks, "candidate_beta")

    assert query_bm25("saneamento básico ferrovias", candidate="candidate_beta") == []


def test_query_bm25_top_k_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )

    chunks = [
        {"id": "c1", "text": "Reforma tributária e simplificação de impostos."},
        {"id": "c2", "text": "Reforma agrária e incentivo à agricultura familiar."},
        {"id": "c3", "text": "Reforma administrativa e corte de despesas públicas."},
    ]
    build_bm25_index(chunks, "candidate_gamma")

    results = query_bm25("reforma", candidate="candidate_gamma", k=2)
    assert len(results) == 2

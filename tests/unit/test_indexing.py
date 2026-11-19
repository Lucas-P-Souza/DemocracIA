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


def _stored_chunk(chunk_id: str, candidate: str = "lula") -> dict:
    return {"chunk_id": chunk_id, "candidate": candidate}


def _indexing_env(monkeypatch, events: list[str], stored: dict, embed_error: bool = False):
    import numpy as np

    from democracia.indexing import pipeline
    from democracia.schemas import Candidate, Chunk

    candidate = Candidate(
        slug="lula", name="Lula", party="PT", party_acronym="PT", pdf_filename="lula.pdf"
    )
    new_chunk = Chunk(
        chunk_id="new_1",
        candidate="lula",
        party="PT",
        start_page=1,
        end_page=1,
        section_path="Saúde",
        chunk_type="text",
        text="Ampliar as Unidades Básicas de Saúde.",
        embedding_text="[Lula | Saúde]\nAmpliar as Unidades Básicas de Saúde.",
        token_count=12,
    )

    class _Embedder:
        def encode_documents(self, texts: list[str]):
            if embed_error:
                raise RuntimeError("CUDA out of memory")
            return np.zeros((len(texts), 4))

    monkeypatch.setattr(pipeline, "get_candidate_info", lambda slug: candidate)
    monkeypatch.setattr(pipeline, "load_blocks", lambda slug: ["block"])
    monkeypatch.setattr(pipeline, "chunk_blocks", lambda blocks, cand: [new_chunk])
    monkeypatch.setattr(pipeline, "load_all_chunks_from_disk", lambda: dict(stored))
    monkeypatch.setattr(pipeline, "save_all_chunks_to_disk", lambda d: events.append("save"))
    monkeypatch.setattr(pipeline, "upsert_chunks", lambda c, e: events.append("upsert"))
    monkeypatch.setattr(
        pipeline, "delete_chunks", lambda ids: events.append(f"delete:{sorted(ids)}")
    )
    monkeypatch.setattr(pipeline, "build_bm25_index", lambda c, s: events.append("bm25"))
    return pipeline, _Embedder()


def test_run_indexing_writes_new_chunks_before_removing_stale_ones(monkeypatch) -> None:
    events: list[str] = []
    stored = {"old_1": _stored_chunk("old_1"), "zema_1": _stored_chunk("zema_1", "zema")}
    pipeline, embedder = _indexing_env(monkeypatch, events, stored)

    pipeline.run_indexing("lula", embedder=embedder)

    assert events == ["upsert", "delete:['old_1']", "save", "bm25"]


def test_run_indexing_keeps_old_chunks_when_embedding_fails(monkeypatch) -> None:
    import pytest

    events: list[str] = []
    pipeline, embedder = _indexing_env(
        monkeypatch, events, {"old_1": _stored_chunk("old_1")}, embed_error=True
    )

    with pytest.raises(RuntimeError):
        pipeline.run_indexing("lula", embedder=embedder)

    assert events == []


def test_run_indexing_rebuild_keeps_collection_when_embedding_fails(monkeypatch) -> None:
    import pytest

    events: list[str] = []
    pipeline, embedder = _indexing_env(
        monkeypatch, events, {"new_1": _stored_chunk("new_1")}, embed_error=True
    )
    monkeypatch.setattr(
        "democracia.indexing.store.delete_candidate", lambda slug: events.append("delete_all")
    )

    with pytest.raises(RuntimeError):
        pipeline.run_indexing("lula", rebuild=True, embedder=embedder)

    assert events == []


def test_run_indexing_rebuild_reencodes_every_chunk_without_wiping_first(monkeypatch) -> None:
    events: list[str] = []
    stored = {"new_1": _stored_chunk("new_1"), "old_1": _stored_chunk("old_1")}
    pipeline, embedder = _indexing_env(monkeypatch, events, stored)
    monkeypatch.setattr(
        "democracia.indexing.store.delete_candidate", lambda slug: events.append("delete_all")
    )

    pipeline.run_indexing("lula", rebuild=True, embedder=embedder)

    assert events == ["upsert", "delete:['old_1']", "save", "bm25"]


def test_save_all_chunks_to_disk_replaces_file_atomically(tmp_path, monkeypatch) -> None:
    import json

    from democracia.indexing import pipeline

    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )
    pipeline.save_all_chunks_to_disk({"a": {"chunk_id": "a", "candidate": "lula"}})
    pipeline.save_all_chunks_to_disk({"b": {"chunk_id": "b", "candidate": "zema"}})

    lines = (tmp_path / "index" / "chunks.jsonl").read_text().splitlines()
    assert [json.loads(line)["chunk_id"] for line in lines] == ["b"]
    assert [p.name for p in (tmp_path / "index").iterdir()] == ["chunks.jsonl"]


def test_save_all_chunks_to_disk_writes_a_world_readable_file(tmp_path, monkeypatch) -> None:
    from democracia.indexing import pipeline

    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )
    pipeline.save_all_chunks_to_disk({"a": {"chunk_id": "a", "candidate": "lula"}})

    assert (tmp_path / "index" / "chunks.jsonl").stat().st_mode & 0o777 == 0o644


def test_save_all_chunks_to_disk_keeps_previous_file_when_write_fails(
    tmp_path, monkeypatch
) -> None:
    import pytest

    from democracia.indexing import pipeline

    monkeypatch.setattr(
        "democracia.settings.Settings.index_dir", property(lambda self: tmp_path / "index")
    )
    pipeline.save_all_chunks_to_disk({"a": {"chunk_id": "a", "candidate": "lula"}})
    before = (tmp_path / "index" / "chunks.jsonl").read_text()

    with pytest.raises(TypeError):
        pipeline.save_all_chunks_to_disk({"b": {"chunk_id": "b", "bad": object()}})

    assert (tmp_path / "index" / "chunks.jsonl").read_text() == before
    assert [p.name for p in (tmp_path / "index").iterdir()] == ["chunks.jsonl"]

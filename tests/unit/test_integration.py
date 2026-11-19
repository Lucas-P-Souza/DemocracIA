import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from democracia.ingestion.pipeline import PIPELINE_VERSION, run_ingestion


def test_pipeline_integration(monkeypatch) -> None:
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        pdf_file = tmp_path / "plano_governo_silva.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text(pymupdf.Point(50, 50), "GOVERNMENT PLAN")
        page.insert_text(pymupdf.Point(50, 100), "Public health and infrastructure investments.")
        page.insert_text(pymupdf.Point(50, 150), "# Health\n\nExpansion of primary care units.")
        doc.save(pdf_file)
        doc.close()

        def mock_get_candidate_info(slug: str) -> dict[str, str]:
            return {"slug": "silva-2026", "pdf_filename": "plano_governo_silva.pdf"}

        monkeypatch.setattr(
            "democracia.ingestion.pipeline.get_candidate_info", mock_get_candidate_info
        )
        monkeypatch.setattr("democracia.ingestion.pipeline.PROJECT_ROOT", tmp_path)

        (tmp_path / "data" / "raw").mkdir(parents=True)
        (tmp_path / "data" / "processed").mkdir(parents=True)
        (tmp_path / "data" / "raw" / "plano_governo_silva.pdf").write_bytes(pdf_file.read_bytes())

        run_ingestion("silva-2026", force=True)

        processed_dir = tmp_path / "data" / "processed" / "silva-2026"
        assert processed_dir.exists()

        meta_file = processed_dir / "meta.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text())
        assert meta["n_pages"] == 1
        assert meta["pipeline_version"] == PIPELINE_VERSION

        pages_dir = processed_dir / "pages"
        assert len(list(pages_dir.glob("*.md"))) == 1

        blocks_file = processed_dir / "blocks.jsonl"
        assert blocks_file.exists()
        blocks = [json.loads(line) for line in blocks_file.read_text().splitlines()]
        assert len(blocks) > 0

import json
import random
import sys

import yaml

from democracia.settings import PROJECT_ROOT


def generate_qa_report(slug: str) -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed" / slug
    if not processed_dir.exists():
        print(f"Diretório não encontrado: {processed_dir}")
        return

    meta_file = processed_dir / "meta.json"
    blocks_file = processed_dir / "blocks.jsonl"
    pages_dir = processed_dir / "pages"

    if not meta_file.exists() or not blocks_file.exists():
        print(f"Dados incompletos para {slug}")
        return

    with open(meta_file) as f:
        meta = json.load(f)

    blocks = []
    with open(blocks_file) as f:
        for line in f:
            blocks.append(json.loads(line))

    n_tables = sum(1 for b in blocks if b["block_type"] == "table")
    pages = sorted(pages_dir.glob("*.md"))
    n_empty_pages = 0
    total_non_alpha_ratio = 0.0

    for page_path in pages:
        text = page_path.read_text()
        if len(text.strip()) < 50:
            n_empty_pages += 1

        chars = len(text)
        if chars > 0:
            non_alpha = sum(1 for c in text if not c.isalpha() and not c.isspace())
            total_non_alpha_ratio += non_alpha / chars

    avg_non_alpha = total_non_alpha_ratio / len(pages) if pages else 0.0
    n_pages = meta["n_pages"]
    n_ocr = meta.get("n_ocr_pages", 0)

    qa_md = f"# Relatório de Qualidade (QA) - {slug}\n\n"
    qa_md += f"- **Total de páginas**: {n_pages}\n"
    qa_md += f"- **Páginas com OCR**: {n_ocr} ({n_ocr / n_pages * 100:.1f}%)\n"
    qa_md += (
        f"- **Páginas quase vazias (<50 chars)**: "
        f"{n_empty_pages} ({n_empty_pages / n_pages * 100:.1f}%)\n"
    )

    non_alpha_flag = "ALERTA" if avg_non_alpha > 0.4 else "OK"
    qa_md += (
        f"- **Razão média de caracteres não-alfabéticos**: {avg_non_alpha:.2f} ({non_alpha_flag})\n"
    )
    qa_md += f"- **Total de tabelas estruturadas**: {n_tables}\n\n"

    qa_md += "## Amostra de Páginas (Texto Limpo)\n\n"
    if pages:
        rng = random.Random(42)
        sampled = rng.sample(pages, min(3, len(pages)))
        for p in sampled:
            content = p.read_text()
            qa_md += f"### {p.name}\n"
            qa_md += "```markdown\n"
            qa_md += content[:1000]
            if len(content) > 1000:
                qa_md += "\n... (truncado)\n"
            qa_md += "```\n\n"

    out_path = processed_dir / "qa.md"
    out_path.write_text(qa_md)
    print(f"Relatório gerado: {out_path}")


if __name__ == "__main__":
    slugs = sys.argv[1:]
    if not slugs:
        config_path = PROJECT_ROOT / "config" / "candidates.yaml"
        with open(config_path) as f:
            data = yaml.safe_load(f)
        slugs = [c["slug"] for c in data.get("candidates", [])]

    for target_slug in slugs:
        generate_qa_report(target_slug)

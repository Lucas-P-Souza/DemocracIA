import json
import random

import ollama
import yaml
from pydantic import BaseModel

from democracia.settings import settings

TRAP_QUESTIONS_BY_THEME = [
    (
        "taxes_fiscal",
        "Qual a proposta do candidato para adoção do Bitcoin como moeda de curso forçado no país?",
    ),
    (
        "political_institutional_reform",
        "Como o plano propõe extinguir os tribunais de contas estaduais e municipais?",
    ),
    (
        "infrastructure_transport",
        "Qual o cronograma previsto para estatização de todas as companhias aéreas comerciais?",
    ),
    (
        "education",
        "O que o candidato propõe sobre a obrigatoriedade do ensino de latim no ensino básico?",
    ),
]

COMPARATIVE_TEMPLATES = [
    (
        "health",
        "Como as propostas para redução de filas no SUS se comparam entre os candidatos?",
    ),
    (
        "education",
        "Quais as diferenças entre os candidatos para o financiamento de escolas e creches?",
    ),
    (
        "public_security",
        "Como os planos divergem no combate ao crime organizado e controle de fronteiras?",
    ),
    (
        "economy_employment",
        "Como cada candidato pretende controlar a inflação e estimular a geração de empregos?",
    ),
    (
        "taxes_fiscal",
        "Qual a posição de cada candidato sobre privatizações e responsabilidade fiscal?",
    ),
    (
        "environment_climate",
        "Como as metas de combate ao desmatamento na Amazônia variam entre os planos de governo?",
    ),
    (
        "infrastructure_transport",
        "Quais as prioridades de investimento em portos, ferrovias e rodovias de cada candidato?",
    ),
    (
        "social_assistance_poverty",
        "Como os candidatos estruturam os programas de transferência de renda e combate à pobreza?",
    ),
    (
        "science_technology_innovation",
        "De que maneira cada plano aborda o uso de inteligência artificial no serviço público?",
    ),
    (
        "foreign_policy_defense",
        "Quais as diferenças de alinhamento diplomático e acordos comerciais entre os candidatos?",
    ),
    (
        "agriculture_agrarian",
        "Como os candidatos equilibram o apoio ao agronegócio e à agricultura familiar?",
    ),
    (
        "political_institutional_reform",
        "Quais medidas de reforma administrativa e digitalização do Estado cada candidato propõe?",
    ),
]


class GoldenQuestion(BaseModel):
    id: str
    pergunta: str
    candidato: str | None
    tipo: str
    tema: str
    paginas_esperadas: list[int]
    trecho_chave: str
    observacao: str


def load_chunks() -> list[dict]:
    chunks = []
    with open(settings.index_dir / "chunks.jsonl") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def load_themes() -> list[dict]:
    with open(settings.data_dir.parent / "config" / "themes.yaml") as f:
        return yaml.safe_load(f)["themes"]


def generate_golden_set() -> None:
    chunks = load_chunks()
    themes = load_themes()
    theme_ids = [t["id"] for t in themes]
    candidates = sorted({c["candidate"] for c in chunks})

    rng = random.Random(settings.seed)
    golden_set: list[dict] = []
    q_id = 1

    for cand in candidates:
        cand_chunks = [c for c in chunks if c["candidate"] == cand]
        sampled_chunks = rng.sample(cand_chunks, min(12, len(cand_chunks)))

        for chunk in sampled_chunks:
            prompt = (
                f"Baseado no seguinte trecho do plano de governo do candidato {cand}, "
                "crie UMA pergunta objetiva de um eleitor cuja resposta esteja contida no trecho.\n"
                f"Temas disponíveis: {', '.join(theme_ids)}\n\n"
                f"Trecho:\n{chunk['text']}\n\n"
                "Retorne APENAS um JSON com as chaves: "
                '"pergunta", "trecho_chave" (até 12 palavras literais do trecho) e "tema".'
            )
            try:
                res = ollama.chat(
                    model=settings.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    format="json",
                    options={"temperature": 0.2, "seed": settings.seed},
                )
                data = json.loads(res["message"]["content"])
                selected_theme = data.get("tema")
                if selected_theme not in theme_ids:
                    selected_theme = "others"

                golden_set.append(
                    {
                        "id": f"q{q_id:03d}",
                        "pergunta": data["pergunta"],
                        "candidato": cand,
                        "tipo": "resposta",
                        "tema": selected_theme,
                        "paginas_esperadas": [chunk["start_page"], chunk["end_page"]],
                        "trecho_chave": data["trecho_chave"],
                        "observacao": "",
                    }
                )
                q_id += 1
            except Exception as exc:
                print(f"Failed to generate question for {cand}: {exc}")

        for theme_id, trap_question in TRAP_QUESTIONS_BY_THEME:
            golden_set.append(
                {
                    "id": f"q{q_id:03d}",
                    "pergunta": trap_question,
                    "candidato": cand,
                    "tipo": "nao_aborda",
                    "tema": theme_id,
                    "paginas_esperadas": [],
                    "trecho_chave": "",
                    "observacao": "",
                }
            )
            q_id += 1

    for theme_id, comp_question in COMPARATIVE_TEMPLATES:
        golden_set.append(
            {
                "id": f"q{q_id:03d}",
                "pergunta": comp_question,
                "candidato": None,
                "tipo": "comparativa",
                "tema": theme_id,
                "paginas_esperadas": [],
                "trecho_chave": "",
                "observacao": "",
            }
        )
        q_id += 1

    out_file = settings.data_dir.parent / "eval" / "golden_set.jsonl"
    with open(out_file, "w") as f:
        for question in golden_set:
            f.write(json.dumps(question, ensure_ascii=False) + "\n")

    print(f"Golden set generated at {out_file} ({len(golden_set)} items).")


if __name__ == "__main__":
    generate_golden_set()

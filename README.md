# DemocracIA

Question answering over the government plans of the 14 candidates in the 2026 Brazilian
presidential election, with literal citations checked against the source text.

DemocracIA indexes the plans the candidates filed with the Superior Electoral Court (TSE) and
offers three tools, with a Portuguese interface:

- **Chat:** ask a question about one, several or all candidates. Every statement in the answer
  cites an excerpt that is verified to exist, word for word, in the candidate's plan, and is
  shown with its page and section. When nothing verifiable is found, the system abstains and
  says why.
- **Comparator:** proposals side by side for 15 policy themes, precomputed offline with its own
  extraction path that reuses the chat's literal verification and filters.
- **Game ("De quem é essa proposta?"):** guess the author of a proposal excerpt from which every
  name, party, ballot number and other identifying reference has been filtered out.

Everything runs locally: retrieval models through PyTorch and generation through Ollama. This is
a personal portfolio project; it is not deployed as a public service.

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline build"]
        PDF["Plans filed with the TSE (PDF)"] --> Extract["pymupdf4llm + Portuguese OCR<br/>Tesseract fallback on sparse pages"]
        Extract --> Clean["Cleaning and structural blocks"]
        Clean --> Chunk["Section-level chunks (~500 tokens)"]
        Chunk --> Dense[("ChromaDB<br/>bge-m3 embeddings")]
        Chunk --> Sparse[("BM25 index<br/>per candidate")]
        Chunk --> Game[("Game question bank")]
    end

    subgraph Answer["Answer pipeline (per candidate)"]
        Q["Question"] --> Hybrid["Dense top 15 + BM25 top 15<br/>Reciprocal Rank Fusion"]
        Dense --> Hybrid
        Sparse --> Hybrid
        Hybrid --> Rerank["bge-reranker-v2-m3<br/>top 4"]
        Rerank --> Gate{"Score >= 0.077?"}
        Gate -- no --> Abstain["Abstain with reason code"]
        Gate -- yes --> LLM["Local LLM via Ollama<br/>JSON statements + citations"]
        LLM --> Verify["Literal citation verification<br/>number, topic, attribution, duplicate filters"]
        Verify -- nothing left --> Abstain
        Verify --> Out["Verified statements<br/>with source spans"]
    end

    Out --> API["FastAPI + React UI / Streamlit / CLI"]
    subgraph Comparator["Comparator (offline, per theme and candidate)"]
        ThemeQ["Theme name, description, keyword groups"] --> ThemeHybrid["Hybrid top 15 per query, union<br/>reranked against theme anchor, top 4"]
        Dense --> ThemeHybrid
        Sparse --> ThemeHybrid
        ThemeHybrid --> Extract["qwen2.5:7b-instruct<br/>up to two attempts, statements + citations"]
        Extract --> CompVerify["Literal verification, topic drift,<br/>statement form, past-action filters"]
    end

    CompVerify --> Comparisons[("Precomputed comparisons")]
    Comparisons --> API
    Game --> API
```

| Stage | Implementation |
|---|---|
| Extraction | `pymupdf4llm` with Portuguese OCR at 300 dpi; full-page Tesseract OCR for pages under 200 characters |
| Chunking | Paragraphs and lists of one section grouped up to 500 tokens (600 max); tables split by rows with the header repeated |
| Retrieval | Per candidate: `BAAI/bge-m3` in ChromaDB and BM25, top 15 each, Reciprocal Rank Fusion (k = 60) |
| Reranking | `BAAI/bge-reranker-v2-m3` cross-encoder, top 4 chunks per candidate |
| Relevance gate | Chat only: cross-encoder score >= 0.077, calibrated by balanced accuracy; the comparator has none |
| Generation | Ollama, `qwen2.5:7b-instruct` (misses the false abstention target in the evaluation; `qwen2.5:3b-instruct` is faster but misses two of the three targets); JSON schema output, temperature 0 |
| Verification | Exact normalized substring match on word boundaries, plus number, topic-drift, attribution and duplicate filters |
| Interfaces | FastAPI backend with a React/TypeScript frontend, a Streamlit app and a Typer CLI |

The index currently holds 1,616 chunks for the 14 plans (ingestion pipeline 1.3.0). Details
are in [`docs/methodology.md`](docs/methodology.md) and the design rationale in
[`docs/decisions.md`](docs/decisions.md).

## How answers are verified

1. Retrieval runs separately for each candidate, so longer plans do not crowd out shorter ones.
2. Chunks scoring below the relevance gate are not sent to the model. If no chunk of any
   candidate passes, the system abstains without calling the LLM.
3. The model must return JSON statements, each citing a chunk ID and an excerpt copied from it.
4. A citation is accepted only if the excerpt, after normalizing case, accents, punctuation
   variants, spacing and markup, is an exact substring of the cited chunk that starts and ends
   on word boundaries and has at least 20 characters. There is no fuzzy matching.
5. The displayed excerpt is the matching span of the plan text, not the model's copy.
6. Statements are then dropped if they state numbers or numbered identifiers absent from the
   cited excerpts, say something their excerpts do not back (little shared wording, a flipped
   negation or an opposite policy verb), drift from the question, attribute the content to
   another candidate, or repeat an earlier statement. The interface lists how many statements
   were dropped and why.
7. If nothing survives, the answer abstains with a reason: below the relevance gate, no basis
   found by the model, invalid model output, no verified statements, or time budget exceeded
   (each chat request has a 150-second budget).

**Limits.** Verification proves that the quoted excerpt exists in the plan at the page shown.
It does not prove that the model's statement is entailed by the excerpt: there is no natural
language inference check, so a statement can overstate or generalize a correctly quoted
excerpt. The number filter covers only invented or altered figures. Answers come from a small
local model and can be incomplete; the interface asks users to check the cited source.

## Quickstart

### Requirements

- Linux or macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/).
- [Ollama](https://ollama.com/) running locally.
- Tesseract with Portuguese language data, for OCR of image-based pages
  (`sudo apt install tesseract-ocr tesseract-ocr-por` on Debian/Ubuntu).
- Node.js and npm, for the React frontend.
- An NVIDIA GPU is optional. Embedding the corpus and reranking are much faster on CUDA, and
  the code falls back to the CPU when no GPU or not enough memory is available.

### Setup

```bash
uv sync
ollama pull qwen2.5:7b-instruct   # chat and offline comparator
ollama pull qwen2.5:3b-instruct   # optional, faster and less accurate
```

The plans are not versioned. Download each candidate's plan from
[DivulgaCandContas](https://divulgacandcontas.tse.jus.br) and save it in `data/raw/` with the
`pdf_filename` given in `config/candidates.yaml`. Settings can be overridden with environment
variables or a `.env` file; see [`.env.example`](.env.example).

### Build the data

```bash
uv run democracia ingest              # PDF -> cleaned pages and structural blocks
uv run democracia index               # chunks, ChromaDB embeddings and BM25 indexes
uv run democracia build-comparisons   # comparator cells (qwen2.5:7b-instruct)
uv run democracia build-game          # game question bank
```

Each command accepts `--help`. `ingest` and `index` take `--slug` to process one candidate;
ingestion skips plans whose PDF and pipeline version did not change, and comparison files are
rebuilt only when the index or the generation settings changed. The comparisons in
`data/comparisons/` and the game bank in `data/game/questions.json` are versioned, so the
comparator and the game work without the last two steps; the chat needs the index.

### Run

```bash
make build-front   # build the React app into frontend/dist
make web           # FastAPI on port 8000, serving the API and the built frontend
```

Open `http://localhost:8000`. For frontend development, run `npm run dev` in `frontend/`
(port 3000, proxying `/api` to port 8000). `make web` binds to `127.0.0.1`; exposing it
to a network requires changing the host explicitly, and there is no authentication.

API settings (environment variables or `.env`):

- `API_CORS_ORIGINS`: allowed origins, as a comma-separated list
  (`https://a.example,https://b.example`) or a JSON array. Wildcards are rejected.
- `API_RATE_LIMIT_REQUESTS` and `API_RATE_LIMIT_WINDOW_SECONDS`: per-client limit on the
  endpoints that cost LLM calls or reveal game answers (default 30 per 60 seconds, `0`
  disables it). Exceeding it returns HTTP 429.
- `API_TRUST_FORWARDED_FOR`: set to `true` only behind a reverse proxy that appends the peer
  address to `X-Forwarded-For`, so each user gets their own bucket (default `false`).

The Streamlit app offers the same three tools:

```bash
make app           # http://localhost:8501
```

From the terminal:

```bash
uv run democracia ask "Quais as propostas para a saúde pública?" --candidate lula
uv run democracia search "saneamento básico" --candidate zema
```

## Project structure

```text
DemocracIA/
├── config/
│   ├── candidates.yaml        # Candidates, parties, ballot numbers, aliases, registration status
│   ├── themes.yaml            # Policy themes with PT-BR names, descriptions and keywords
│   └── game_denylist.yaml     # Terms that reveal the author of a game excerpt
├── data/                      # Raw PDFs, processed pages and indexes are git-ignored
│   ├── comparisons/           # Precomputed comparator cells, one file per theme
│   └── game/questions.json    # Game question bank
├── docs/
│   ├── methodology.md         # Pipeline, verification and evaluation methods
│   └── decisions.md           # Architecture decision records
├── eval/
│   ├── golden_set_v2.jsonl    # 94 questions: answerable, not addressed, comparative
│   ├── validate_golden_set.py # Checks the golden set against the PDFs and the index
│   ├── run_retrieval_eval.py  # Retrieval ablation and gate calibration
│   ├── run_generation_eval.py # Citation, abstention and comparative coverage metrics
│   ├── run_classifier_eval.py # Evaluation of the experimental classifier heads
│   └── reports/               # Generated reports
├── frontend/                  # React + TypeScript + Tailwind (Vite)
├── scripts/                   # Smoke test, ingestion QA report, chunk labeling export
├── src/democracia/
│   ├── api/                   # FastAPI app: chat, candidates, comparisons, game, stats
│   ├── app/                   # Streamlit app
│   ├── classify/              # Experimental classifier heads, not used by any pipeline
│   ├── comparator/            # Offline comparator build
│   ├── evaluation/            # Golden set schema, validation and metrics
│   ├── game/                  # Excerpt selection, masking, denylist and game engine
│   ├── generation/            # LLM clients, prompts, query rewriting, verification, pipeline
│   ├── indexing/              # Chunking, embeddings, ChromaDB and BM25
│   ├── ingestion/             # PDF extraction, cleaning and block structure
│   ├── retrieval/             # Hybrid search, reranker and relevance gate
│   ├── candidates.py          # Candidate loading and display order
│   ├── cli.py                 # Typer CLI
│   ├── schemas.py             # Pydantic models
│   ├── settings.py            # Configuration (pydantic-settings)
│   └── textutils.py           # Normalization for matching and literal verification
└── tests/unit/                # Unit tests with mocked models and LLM
```

`src/democracia/classify` holds PyTorch heads for theme and proposal classification. With no
labeled data available they were trained on synthetic data, and their output is not used by
retrieval, the comparator or the game.

## Testing and quality checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest
```

`make lint` and `make test` run the same commands. The tests replace the embedding model, the
reranker and the LLM with fakes, so they run without a GPU or Ollama; the chunking tests load
the `bge-m3` tokenizer, which is downloaded from Hugging Face on first use. There is no CI; the
checks are run locally, and the pre-commit hooks run Ruff.

## Evaluation

The golden set (`eval/golden_set_v2.jsonl`) has 94 questions written from the PDFs and covering
all 14 candidates:

- 56 answerable questions (4 per candidate), each with the expected page range and a key excerpt;
- 28 `not_addressed` traps (2 per candidate) on topics absent from that plan but present in
  other plans;
- 10 comparative questions, each listing the plans that address the topic.

`eval/validate_golden_set.py` checks every key excerpt against the PDF pages and the index, and
verifies trap absence and comparative coverage by keyword matching.

```bash
uv run python eval/validate_golden_set.py
uv run python eval/run_retrieval_eval.py                             # make eval
uv run python eval/run_generation_eval.py                            # chat model
uv run python eval/run_generation_eval.py --model qwen2.5:7b-instruct
```

- **Retrieval:** Recall@3/5/10 (share of answerable questions with a hit in the top k, where a
  hit is a chunk of the question's candidate containing the key excerpt), MRR and nDCG@10, for
  dense, BM25, hybrid and hybrid with reranking, plus gate calibration by balanced accuracy.
  Page-overlap hits are reported apart as Page Recall@5.
- **Generation:** valid citation rate over generated statements, correct abstention on traps,
  false abstention on answerable questions, discards by reason, comparative coverage and
  latency.

Reports are written to `eval/reports/` with the date, commit and configuration of the run.

Known limitations of the evaluation:

- The golden set is small (four answerable questions and two traps per candidate), so
  per-candidate rates move in steps of 25 to 50 points.
- The gate threshold is calibrated on the same questions used to report gate performance; a
  two-fold held-out check is reported alongside.
- Trap absence and comparative expectations come from keyword matching, not from a full manual
  reading of every plan.
- The valid citation rate measures whether excerpts exist in the plan, not whether statements
  are faithful to them.

## Evaluation results

Setup: golden set v2 (56 answerable, 28 `not_addressed` traps, 10 comparative questions), the
production index with 1,616 chunks, `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3`,
gate threshold 0.077. The retrieval report was run at commit `43e1738`, the generation reports at
`1ec5608` (`qwen2.5:3b-instruct`) and `af5606d` (`qwen2.5:7b-instruct`). Full reports are in
`eval/reports/`.

Retrieval (500-token chunks, 56 answerable questions):

| Mode | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| dense | 0.929 | 0.946 | 1.000 | 0.798 | 0.849 |
| bm25 | 0.821 | 0.893 | 0.929 | 0.711 | 0.762 |
| hybrid | 0.893 | 0.982 | 1.000 | 0.789 | 0.840 |
| hybrid+rerank | 0.982 | 1.000 | 1.000 | 0.893 | 0.922 |

Relevance gate (hybrid+rerank): the calibrated threshold is 0.050 (balanced accuracy 0.920,
answerable passed 0.946, traps blocked 0.893). The configured threshold, 0.077, has balanced
accuracy 0.920, answerable passed 0.911 and traps blocked 0.929. In a two-fold held-out check,
the threshold calibrated on each half (0.05 and 0.0785) reaches balanced accuracy 0.946 and
0.875 on the other half.

Generation (targets in parentheses):

| Metric | `qwen2.5:3b-instruct` | `qwen2.5:7b-instruct` |
|---|---:|---:|
| Valid citation rate (>= 85%) | 76.2% (fail) | 91.6% (pass) |
| Correct abstention on traps (>= 80%) | 100.0% (pass) | 100.0% (pass) |
| False abstention on answerable (<= 15%) | 25.0% (fail) | 17.9% (fail) |
| Comparative abstention rate | 10.0% | 0.0% |
| Comparative mean coverage of expected candidates | 38.2% | 47.3% |
| Median latency, single-candidate questions | 3.22 s | 7.83 s |
| p90 latency | 5.03 s | 19.51 s |
| Invalid JSON responses (107 LLM calls) | 0 | 0 |

Limitations: the set is small, so per-candidate rates move in large steps. The gate threshold
was chosen on the same questions used to report it, and balanced accuracy is equal at 0.050 and
0.077. The 3B model misses two of the three guardrail targets, and the 7B model misses the
false abstention target (17.9% against at most 15%). On comparative questions the answers cover
38.2% (3B) and 47.3% (7B) of the plans expected. Verification checks that
the cited excerpt exists in the plan, not that the statement is entailed by it. There is no CI,
and the evaluation runs only locally.

## Neutrality and legal notes

- DemocracIA is an independent, educational project. It is not affiliated with the TSE, any
  party or any campaign.
- It does not rank candidates or proposals and does not recommend a vote.
- The only sources are the government plans filed by the candidates with the TSE and published
  on DivulgaCandContas. Answers are generated by a language model and can contain errors; each
  statement links to the page and excerpt it relies on.
- Retrieval gives every candidate the same number of chunks, and candidates are listed in
  alphabetical order of ballot name.
- Candidate status: Pablo Marçal's registration was rejected by the TSE on 11/09/2026, and
  Leonardo Avalanche withdrew on 30/09/2026. Their plans remain in the corpus because they were
  filed with the TSE, and the interfaces show their status next to their content.

## License

The source code is released under the [MIT License](LICENSE). The license does not cover the
government plans, which belong to their authors, including the excerpts stored in `data/`.
Dependencies keep their own licenses; in particular, PDF extraction uses PyMuPDF, which is
distributed under the AGPL-3.0 or a commercial license.

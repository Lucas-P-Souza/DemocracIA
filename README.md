# DemocracIA — Advanced RAG & Civic Tech Electoral Engine (2026)

[![Python 3.12](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-green.svg)](https://www.trychroma.com/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![Tests](https://img.shields.io/badge/pytest-65_passed-success.svg)](tests/)

An enterprise-grade, verifiable Retrieval-Augmented Generation (RAG) platform that indexes, retrieves, compares, and audits official presidential government plans protocolled at the Superior Electoral Court (TSE) for the 2026 Brazilian elections.

Designed with a **Zero-Hallucination Guardrail Architecture**: no claim is presented to the user without literal string verification against the underlying document page.

---

## Key Features

1. **Verifiable Conversational Chatbot (`1_Chatbot`):**
   - Synthesizes answers strictly bounded by retrieved excerpts.
   - Programmatic post-generation citation verification (`verify_answer`): validates literal substrings and fuzzy string alignment (`rapidfuzz >= 92.0`).
   - Relevancy gate powered by cross-encoder reranking: automatically abstains when queries ask about unaddressed or non-existent topics.
   - Conversational query rewriting for multi-turn dialogues with technical inspection drawer.

2. **Thematic Multi-Candidate Comparator (`2_Comparador`):**
   - Side-by-side proposal matrices across 16 public policy axes (Health, Education, Security, Fiscal Policy, Infrastructure).
   - Offline precomputation pipeline with cached topic statements and source links.
   - Instantaneous page loads with zero runtime LLM timeouts or token overhead.

3. **"De quem é essa proposta?" Civic Game (`3_Jogo`):**
   - Interactive civic engagement game with 10 rounds per match.
   - Zero real-time LLM inference: proposals are extracted, pre-approved, and masked offline.
   - Deterministic entity masking (`[CANDIDATO]`, `[PARTIDO]`, `[NÚMERO]`) with heuristic rejection for identity leaks.
   - Immediate feedback revealing candidate identity, document page, section path, and TSE link.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion"]
        PDF["Official PDF Plans (TSE)"] --> LayoutExtract["PyMuPDF4LLM (Layout-Aware)"]
        LayoutExtract --> OCR["OCR Fallback (Tesseract)"]
        OCR --> Struct["Structural Chunker (Markdown Headings)"]
    end

    subgraph Indexing ["2. Hybrid Indexing"]
        Struct --> Dense["Dense Embeddings (BAAI/bge-m3)"]
        Struct --> Sparse["Sparse Lexical Index (BM25Okapi)"]
        Dense --> ChromaDB[("ChromaDB Vector Store")]
        Sparse --> BM25Index[("BM25 Pickle Index")]
    end

    subgraph Retrieval ["3. Per-Candidate Hybrid Retrieval"]
        Query["User Query"] --> SearchDense["ChromaDB Top-30 per Candidate"]
        Query --> SearchBM25["BM25 Top-30 per Candidate"]
        SearchDense & SearchBM25 --> RRF["Reciprocal Rank Fusion (RRF-60)"]
        RRF --> Rerank["Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)"]
        Rerank --> Gate{"Relevance Gate (Score ≥ 0.05)"}
    end

    subgraph Generation ["4. Guarded Synthesis"]
        Gate -- No --> Abstain["Programmatic Abstention (Zero LLM Call)"]
        Gate -- Yes --> LLM["Structured LLM Call (Pydantic Schema)"]
        LLM --> Verify{"Citation Verification Guardrail"}
        Verify -- Unbacked Claims Pruned --> VerifiedAnswer["Verified Statements with Badges"]
        Verify -- All Claims Discarded --> Abstain
    end

    subgraph UI ["5. Streamlit Multipage Application"]
        VerifiedAnswer --> ChatPage["1_Chatbot"]
        PrecomputedData[("data/comparisons/*.json")] --> CompPage["2_Comparador"]
        PrecomputedGame[("data/game/questions.json")] --> GamePage["3_Jogo"]
    end
```

---

## Empirical Benchmark Results

### 1. Retrieval & Ablation Study

Measured on the first golden set (36 answerable policy questions and 12 out-of-scope trap questions covering 3 candidates). That set was replaced by `eval/golden_set_v2.jsonl` (56 answerable, 28 not-addressed and 10 comparative questions across all 14 candidates); these figures have not yet been re-measured on it:

| Retrieval Configuration | Recall@3 | Recall@5 | Recall@10 | MRR |
|:---|---:|---:|---:|---:|
| Lexical BM25 (Normalized PT-BR) | 0.944 | 0.972 | 0.972 | 0.872 |
| Dense Embedding (`bge-m3`) | 0.944 | 0.944 | 0.944 | 0.884 |
| Hybrid RRF-60 | 0.972 | 0.972 | 0.972 | 0.916 |
| **Hybrid RRF-60 + Cross-Encoder Rerank** | **0.944** | **0.972** | **0.972** | **0.918** |

- **Optimal Gate Threshold:** `0.05` (Cross-encoder score)
- **Gate F1 Score on Traps vs Answers:** `0.986`

### 2. Guardrail & Generation Evaluation (`qwen2.5:7b-instruct`)

| Guardrail Metric | Engineering Target | Empirical Result | Status |
|:---|:---:|:---:|:---:|
| **Valid Citation Rate** | $\ge 85.0\%$ | **100.0%** | **PASS** |
| **Correct Abstention on Traps** | $\ge 80.0\%$ | **91.7%** | **PASS** |
| **False Abstention on Valid Queries** | $\le 15.0\%$ | **2.8%** | **PASS** |
| **Trap Hallucination Rate** | $\le 20.0\%$ | **8.3%** | **PASS** |
| **Average Query Latency** | - | **0.86s** | - |

---

## Tech Stack

- **Core & RAG Engine:** Python 3.12+, PyTorch, Pydantic v2, `pymupdf4llm`.
- **Embeddings & Reranking:** `BAAI/bge-m3` (1024-d, fp16/CUDA), `BAAI/bge-reranker-v2-m3`.
- **Vector & Lexical Storage:** ChromaDB (persistent local instance), `rank-bm25`.
- **LLM Abstraction Layer:** Native `LLMClient` protocol supporting local Ollama (`qwen2.5:7b-instruct`, `llama3.1:8b`) and Google GenAI Gemini with persistent disk caching.
- **Frontend & CLI:** Streamlit Multipage, Typer, Rich Console.
- **Tooling & Code Quality:** `uv` package manager, `ruff` (linter & formatter), `mypy` (strict typing), `pytest`.

---

## Project Structure

```text
DemocracIA/
├── config/
│   ├── candidates.yaml          # Candidate metadata, aliases, ballot numbers
│   └── themes.yaml              # Public policy taxonomy with PT-BR domain keywords
├── data/
│   ├── raw/                     # Original TSE candidate PDF files (git-ignored)
│   ├── processed/               # Extracted Markdown and block structures
│   ├── index/                   # ChromaDB vector store and BM25 serialized indexes
│   ├── models/                  # PyTorch heads and label mappings
│   ├── comparisons/             # Precomputed thematic comparison JSON files
│   └── game/                    # Precomputed, approved guessing game questions
├── docs/
│   ├── decisions.md             # Architecture Decision Records (ADR-001 to ADR-006)
│   ├── metodologia.md           # Formal evaluation methodology and mathematical formulation
│   └── roteiro_video.md         # Video demonstration pitch script for LinkedIn
├── eval/
│   ├── golden_set_v2.jsonl      # Reviewed dataset: answerable, not-addressed, comparative
│   ├── validate_golden_set.py   # Checks excerpts, pages and trap keywords against the plans
│   ├── run_retrieval_eval.py    # Automated retrieval ablation benchmark
│   ├── run_generation_eval.py   # Guardrail and generation verification benchmark
│   ├── run_classifier_eval.py   # PyTorch classifier benchmark
│   └── reports/                 # Benchmark output markdown summaries
├── src/democracia/
│   ├── app/                     # Streamlit application
│   │   ├── Home.py              # Main landing page with neutrality disclaimer
│   │   ├── helpers.py           # Answer markdown formatting and candidate labels
│   │   └── pages/
│   │       ├── 1_Chatbot.py     # Interactive verifiable chat page
│   │       ├── 2_Comparador.py  # Side-by-side thematic comparator page
│   │       └── 3_Jogo.py        # Proposal guessing game page
│   ├── classify/                # PyTorch classifier heads and dataset pipeline
│   ├── comparator/              # Offline thematic comparison builder
│   ├── game/                    # Entity masking, leakage filter and game engine
│   ├── generation/              # LLM clients, prompts, query rewriting and citation verification
│   ├── indexing/                # Chunking, embedder and Chroma/BM25 storage
│   ├── ingestion/               # PDF extraction, cleaning and block parser
│   ├── retrieval/               # Hybrid RRF search, cross-encoder reranker and gate
│   ├── cli.py                   # Typer CLI application
│   ├── schemas.py               # Pydantic domain models
│   ├── settings.py              # Central environment configuration
│   └── textutils.py             # Linguistic normalization (NFKC, dehyphenation)
└── tests/
    └── unit/                    # 65 automated unit tests across all modules
```

---

## Quickstart & Installation

### 1. Prerequisites
- Linux / macOS (tested on Ubuntu 24.04).
- Python 3.12+ and [uv](https://github.com/astral-sh/uv).
- (Optional) NVIDIA GPU with CUDA for accelerated embeddings.
- (Optional) [Ollama](https://ollama.com/) running locally for live LLM generation:
  ```bash
  ollama run qwen2.5:7b-instruct
  ```

### 2. Setup Environment
```bash
git clone https://github.com/Lucas-P-Souza/DemocracIA.git
cd DemocracIA
uv sync
```

### 3. Run Pipeline via CLI
```bash
# 1. Ingest PDF plans into structured markdown
uv run python -m democracia.cli ingest

# 2. Build structural chunks, vector store and BM25 index
uv run python -m democracia.cli index

# 3. Classify chunks into policy themes and proposals (PyTorch)
uv run python -m democracia.cli classify

# 4. Precompute thematic comparisons
uv run python -m democracia.cli build-comparisons

# 5. Build proposal guessing game database
uv run python -m democracia.cli build-game

# 6. Ask questions via terminal
uv run python -m democracia.cli ask "Quais as propostas para a saúde pública?"
```

### 4. Launch Web Application
```bash
uv run streamlit run src/democracia/app/Home.py
```
Access `http://localhost:8501` to use the Chatbot, Comparator, and Game.

---

## Testing & Quality Gates

Run full test suite and static analysis:
```bash
# Code style and formatting
uv run ruff check .
uv run ruff format --check .

# Static type checking
uv run mypy src/

# Test suite (65 tests)
uv run pytest -v
```

---

## Neutrality & Civic Tech Disclaimer

DemocracIA is an independent, open-source educational civic technology project.
- **Source of Truth:** All content is grounded strictly in the official government plans submitted by candidates to the Brazilian Superior Electoral Court (TSE).
- **No Political Alignment:** The system does not endorse candidates, rank political parties, or emit value judgments on political ideologies.
- **Auditable Provenance:** Every statement generated provides exact page numbers and verifiable quotes pointing to official documents.

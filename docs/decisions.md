# Architecture Decision Records (ADRs)

## ADR-001: Layout-Aware PDF Extraction with PyMuPDF4LLM and OCR Fallback
- **Context:** Candidate government plans vary widely in layout (multi-column pages, embedded tables, and occasional scanned graphics).
- **Decision:** Use `pymupdf4llm.to_markdown(..., page_chunks=True)` as the primary extractor, preserving 1-indexed page numbers and Markdown table syntax. When a page yields fewer than 200 characters, trigger a page-level Tesseract OCR fallback (`language="por"`) without aborting the pipeline if OCR is unavailable.
- **Consequences:** Fast extraction across all initial candidates with preserved table structure and page-level provenance required for citation verification.

## ADR-002: Structural Chunking and Contextual Embedding Prefixes
- **Context:** Fixed-window character splitting breaks Markdown tables and separates list items from their section headings, degrading retrieval precision on policy proposals.
- **Decision:** Segment pages into typed blocks (`paragraph`, `list`, `table`) while tracking the Markdown heading stack (`section_path`). Keep tables intact (splitting oversized tables across rows while repeating the header), group same-section paragraphs up to `chunk_target_tokens`, and prepend `[Candidate | Section Path]` to `embedding_text`.
- **Consequences:** Chunks retain structural coherence and disambiguate candidate/topic context during dense retrieval.

## ADR-003: Per-Candidate Hybrid Retrieval (ChromaDB + BM25) with Cross-Encoder Reranking
- **Context:** Government plans differ in document length and vocabulary density. Global top-k retrieval over-represents longer plans, while dense-only search can miss exact acronyms or program names (e.g., SUS, PAC, CAIXA).
- **Decision:** Execute dense search (`BAAI/bge-m3` on ChromaDB) and lexical search (`BM25Okapi` over normalized Portuguese tokens) independently per candidate (`k=30`), fuse rankings via Reciprocal Rank Fusion (`rrf_k=60`), and rerank the top candidates with `BAAI/bge-reranker-v2-m3` (`top_k=5`, `gate_threshold=0.05`).
- **Consequences:** Guarantees balanced candidate representation and high precision on both semantic paraphrases and exact policy acronyms while fitting within a 6 GB VRAM budget via explicit model unloading.

## ADR-004: Verifiable Citation Guardrails and LLM Provider Abstraction
- **Context:** LLM hallucinations on electoral proposals carry reputational and informational risk. Users need certainty that any generated claim is backed directly by the candidate's official document.
- **Decision:** Enforce structured output via Pydantic (`GeneratedAnswer`), requiring each statement to attach one or more citations with `chunk_id` and `literal_excerpt`. A programmatic post-generation verification step (`verify_answer`) normalizes excerpts via `textutils.normalize` and validates that each excerpt exists in the referenced chunk (exact substring match or `rapidfuzz.fuzz.partial_ratio >= 92.0`). Any unbacked statement is pruned, and the system abstains if zero verified statements remain or if candidate chunks fail the cross-encoder relevance gate. LLM calls are abstracted through `LLMClient` with local Ollama as default and cached Gemini as reference.
- **Consequences:** Guarantees zero unverified claims reach the end user while maintaining predictable latency and auditability.

## ADR-005: PyTorch Embedding Heads for Thematic Classification and Offline Precomputed Comparisons
- **Context:** Online comparison across multi-candidate plans for 16 taxonomy themes is slow and expensive to compute on every page request. Additionally, chunks contain non-proposal text (diagnostics, boilerplate) that dilute thematic comparisons.
- **Decision:** Train lightweight PyTorch MLP heads (`ThemeHead` and `ProposalHead`) directly on frozen 1024-d `BAAI/bge-m3` chunk embeddings to classify themes and flag actionable proposals. Use an offline pre-computation pipeline (`build-comparisons`) that filters proposal chunks, generates structured topic summaries per candidate and theme, verifies citations programmatically, and caches the results to disk (`data/comparisons/{theme}.json`).
- **Consequences:** Near-instantaneous page loads in the Streamlit UI with 100% verified citations and zero risk of live LLM timeouts or hallucinated policy claims.



# Architecture Decision Records

Parameter values refer to the defaults in `src/democracia/settings.py`. The methods are
described in more detail in [`methodology.md`](methodology.md).

## ADR-001: Layout-aware PDF extraction with OCR fallback

- **Status:** Accepted
- **Context:** The plans range from text-based PDFs with multi-column layouts and tables to
  slide decks whose text is partly or fully rendered as images. Citations must point to a page.
- **Decision:** Extract each page with `pymupdf4llm.to_markdown(page_chunks=True)`, which keeps
  1-indexed pages and Markdown tables, with Portuguese OCR (`por`, 300 dpi) enabled for image
  content. Pages that still yield fewer than 200 characters get a full-page Tesseract OCR pass,
  accepted only when it is longer and passes a readability check. A cleaning stage then removes
  repeated headers and footers, page numbers and unreadable picture text, and repairs
  line-break hyphenation and broken ligatures. Outputs are versioned (`PIPELINE_VERSION`) and
  keyed by the PDF hash, so unchanged plans are skipped.
- **Consequences:** Image-only pages become searchable and every chunk keeps its page range.
  OCR quality varies between plans, and Tesseract with Portuguese language data becomes a system
  dependency for the plans that need it.

## ADR-002: Structural chunking with section-level grouping

- **Status:** Accepted
- **Context:** Fixed-size splitting breaks tables and separates bulleted proposals from the
  heading and introduction that give them meaning. One chunk per list item, the earlier
  behavior, produced fragments too short to rank well.
- **Decision:** Segment pages into typed blocks with a section path, then group consecutive
  paragraph and list blocks of the same section up to 500 tokens (600 maximum, measured with the
  `bge-m3` tokenizer). Oversized groups are split per block: lists by item, paragraphs by sliding
  windows with 12% overlap. Tables are chunked alone and split by rows with the header repeated.
  Chunks under 35 tokens are merged into a same-section neighbor. Only the embedded text gets the
  `[ballot name | section path]` prefix; the stored text is plan text, because it is what BM25,
  the reranker, the prompt and citation verification work on.
- **Consequences:** 1,616 chunks for the 14 plans, each within one section. Chunk size is a
  setting, and `eval/run_retrieval_eval.py --chunk-sizes` rebuilds isolated indexes to compare
  alternatives.

## ADR-003: Per-candidate hybrid retrieval with cross-encoder reranking

- **Status:** Accepted
- **Context:** Plan lengths differ by an order of magnitude, so a global top-k favors long plans.
  Dense search misses exact names of programs and acronyms ("SUS", "PEC", "BR-163"); lexical
  search misses paraphrases.
- **Decision:** For each target candidate, take the top 15 chunks from `bge-m3` dense search
  (ChromaDB, cosine) and the top 15 from BM25 over normalized Portuguese tokens, fuse them with
  Reciprocal Rank Fusion (`k = 60`), drop table-of-contents chunks, and rerank with
  `bge-reranker-v2-m3`, keeping the top 4 per candidate. Questions that name candidates are
  restricted to them.
- **Consequences:** Every candidate gets the same retrieval budget. One query costs one
  embedding, one BM25 lookup and up to 15 cross-encoder pairs per candidate, so a question to all
  14 candidates reranks up to 210 pairs. Models are loaded lazily and can be unloaded to fit a
  small GPU; the web API embeds queries on the CPU and reranks on CUDA when available.

## ADR-004: Literal citation verification

- **Status:** Accepted. Replaces an earlier design that also accepted excerpts with a
  `rapidfuzz` partial ratio of at least 92.
- **Context:** A citation is only useful if the quoted text is really in the plan. Fuzzy matching
  accepted excerpts with a changed number, a dropped negation or a flipped verb, which are the
  errors that matter most in political content.
- **Decision:** The model must return JSON matching `GeneratedAnswer`, with each statement
  citing a `chunk_id` and a `literal_excerpt`. A citation is accepted only if the excerpt, after
  normalization of case, accents, punctuation variants, spacing and markup, is an exact
  substring of the cited chunk that starts and ends on word boundaries and has at least 20
  characters. List bullets and table cells act as barriers. There is no fuzzy fallback. The
  accepted excerpt is replaced by the matching span of the source text, so the quote shown to
  users is plan text. Statements without an accepted citation are discarded, followed by
  filters for unsupported numbers and identifiers, topic drift, cross-candidate attribution and
  duplicates; every discard is counted by reason, and an answer with no remaining statement
  abstains with a reason code.
- **Consequences:** Quotes shown to users are exact plan text, at the cost of discarding
  statements whose excerpt was paraphrased by the model, which raises false abstentions with
  small models. Verification proves that the excerpt exists, not that the statement is entailed
  by it: there is no NLI check, and a statement can still overstate a correctly quoted excerpt.

## ADR-005: Classifier heads and classifier-based comparisons

- **Status:** Superseded by ADR-008 and ADR-009.
- **Context:** The first comparator design filtered chunks with PyTorch heads that classified
  theme and proposal status from frozen `bge-m3` embeddings, then summarized them per theme.
- **Decision:** Replaced. The comparator now calls the chat answer pipeline (ADR-008), and the
  classifier heads are not part of any pipeline (ADR-009).

## ADR-006: Offline guessing game with identity filtering

- **Status:** Accepted
- **Context:** A game asking "whose proposal is this?" is only fair if the excerpt does not name
  or obviously reveal its author, and it must not depend on live generation.
- **Decision:** Build the question bank offline from indexed chunks with
  `democracia build-game`, without any LLM. Skip tables and non-proposal sections, reject
  truncated, markup-heavy and template blocks, and pick the run of blocks with the most
  proposal markers. Use the entity masker as a filter: a block in which it would replace a
  candidate name, alias, party name, acronym or ballot number is rejected instead of being shown
  with placeholders. Reject blocks containing denylisted terms from
  `config/game_denylist.yaml` (self-references, running mates, home states, signature
  programs, slogans). Give every candidate the same number of questions and draw the 10 rounds
  of a game uniformly from the whole bank.
- **Consequences:** Excerpts carry no explicit identity markers, every answer reveals the page,
  section and source link, and the game runs without a model. Style and topic can still hint at
  the author, which is inherent to the game. Candidates with few eligible excerpts lower the
  per-candidate count for everyone.

## ADR-007: Relevance gate calibrated by balanced accuracy

- **Status:** Accepted. Replaces a threshold of 0.05 selected by F1 on the first golden set.
- **Context:** Questions about topics absent from a plan should abstain before generation;
  questions about topics the plan covers should not.
- **Decision:** Pass a chunk to the LLM only if its cross-encoder score is at least `0.077`, and
  abstain with `below_relevance_gate` when no chunk of any target candidate passes. The
  threshold is chosen by `calibrate_gate`: among midpoints of the observed best scores of
  answerable and trap questions, the one maximizing balanced accuracy, with ties resolved toward
  the lower threshold.
- **Consequences:** Questions whose best chunk scores below the threshold cost no LLM call. The
  threshold is
  fitted on the golden set that also reports it, so reported gate rates are optimistic, and
  it must be recalibrated whenever the reranker, chunking or golden set change.

## ADR-008: Comparator through the chat answer pipeline with a dedicated model

- **Status:** Superseded by ADR-011 for retrieval, prompt and filters; the dedicated model remains
- **Context:** Comparing 15 themes across 14 candidates live would take minutes per page.
  A separate summarization path would also need its own guardrails and could drift from the
  chat's behavior.
- **Decision:** `democracia build-comparisons` precomputes each theme and candidate cell by
  calling the same `answer()` function as the chat, with a question built from the theme name
  and description, so cells go through the same gate, literal verification and filters. It
  uses `qwen2.5:7b-instruct` (`COMPARATOR_MODEL`), since offline generation can afford a larger
  model than the interactive chat. Each cell keeps up to three verified statements and a
  status (`covered` or the abstain code), so the interface can tell "no proposal found" from
  "not verifiable". Theme files record an index fingerprint and a build key (question, model,
  prompt version, thresholds, retrieval parameters, candidates) and are rebuilt only when
  either changes.
- **Consequences:** The comparator loads instantly and shares the chat's guarantees and
  limitations. One generic question per theme does not reach every proposal a plan makes on
  that theme, so an empty cell means that nothing verifiable was retrieved for that question,
  not that the plan has no proposal on the theme.

## ADR-009: Classifier heads kept as unused experimental code

- **Status:** Accepted
- **Context:** `src/democracia/classify` contains PyTorch heads for theme and proposal
  classification on `bge-m3` embeddings. There is no labeled training data: when no weights
  exist, the heads are trained on randomly generated embeddings and labels, and the committed
  classifier report shows results no better than chance.
- **Decision:** Keep the module and the `democracia classify` command as experimental code, and
  do not use their output anywhere. Retrieval, the comparator and the game do not read the
  `theme` or `is_proposal` metadata it writes; the game assigns themes with keyword rules.
- **Consequences:** No product behavior depends on an untrained model. The module only becomes
  useful with labeled chunks (`scripts/label_chunks.py` exports a sample for review) and an
  evaluation on held-out data.

## ADR-010: Local LLM generation through a provider abstraction

- **Status:** Accepted
- **Context:** The project runs on a single workstation, and answers are regenerated often during
  evaluation. Hosted APIs add cost, rate limits and a dependency on network access.
- **Decision:** Call models through the `LLMClient` protocol. The default provider is Ollama with
  `qwen2.5:7b-instruct` for the chat and the offline comparator. The 3B model is faster but misses
  two of the three generation targets on golden set v2 (valid citation rate and false abstention),
  so it is not the default; the 7B misses only false abstention (17.9% against at most 15%). Both
  are evaluated in `eval/reports`. Output uses JSON schema output, temperature 0, a fixed seed and an 8,192-token context. A Gemini client with an
  on-disk response cache can be selected globally or per component through settings. Each chat
  request has a 150-second budget; candidates not reached in time are reported as skipped.
- **Consequences:** Everything runs locally, with deterministic decoding. Small local models
  sometimes paraphrase excerpts instead of copying them, which shows up as discarded citations
  and false abstentions; `eval/run_generation_eval.py --model` compares models on the same
  golden set.

## ADR-011: Theme extraction path for the comparator

- **Status:** Accepted, supersedes ADR-008
- **Context:** Running comparator cells through the chatbot `answer()` path with a long "theme + scope" question left 78 of 210 cells uncovered, 55 of them false negatives: the model abstained on partial matches under differently titled sections, the relevance gate (calibrated on short chat questions) blocked terse bulleted plans, and topic drift was measured against the long question.
- **Decision:** Comparator cells use their own path built from the chatbot guardrails (`generate_structured_answer`, `apply_guardrails`). Retrieval unions per-candidate hybrid hits for the theme name, description and keyword groups and reranks the pool against "theme name: keywords"; the model gets a short question, the theme scope and four chunks, and a second attempt reads the next four chunks, keyword-matching ones first. The JSON schema asks for statements before `no_base`, since constrained decoding otherwise commits to abstaining before extraction. There is no relevance gate (`comparator_gate_threshold = None`): `no_base` plus literal verification decide. Statements must open with the ballot name and one of five neutral verbs (`statement_form`) and may not rest only on accounts of past actions (`past_action`: a completed-action verb or "foi/foram" + participle anywhere in the excerpt, with no commitment such as "vamos", a future form or an opening infinitive); topic drift is anchored on the theme keywords and description (0.40, without the excerpt margin). Uncovered cells store the reranked pool and each attempt's outcome.
- **Consequences:** On `eval/comparator_regression.jsonl` (55 must-cover, 11 must-abstain cells) must-cover recall went from 0.00 to 0.91 with must-abstain precision 1.00 and no literal-citation, number or statement-form failures; rebuilding four full themes kept all 50 previously covered cells. A gate calibrated on that set (0.052) would have dropped must-cover recall to 0.76 without blocking any additional absent cell. A build takes about 10 to 15 s per cell on the local GPU.
- **Current state:** The 78 of 210 figure above is the count from the chat-path build and is historical. The comparison files in `data/comparisons/` (15 themes, 210 cells, built with this path) currently have 52 uncovered cells: 23 `model_found_no_basis`, 28 `no_verified_statements` and 1 `invalid_model_output`; the other 158 are `covered`.

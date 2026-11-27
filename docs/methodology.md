# Methodology

This document describes how DemocracIA turns the 2026 presidential government plans into
answers with literal citations, and how retrieval and generation are evaluated. Parameter
values are the defaults in `src/democracia/settings.py`; architectural rationale is in
[`decisions.md`](decisions.md).

## 1. Corpus

The corpus is the set of government plans that the 14 presidential candidates filed with the
Superior Electoral Court (TSE), as published on DivulgaCandContas. One PDF per candidate is
expected in `data/raw/` under the file name configured in `config/candidates.yaml`, which also
holds the party, ballot number, aliases and registration status of each candidate.

Two plans belong to candidates who are no longer on the ballot. They stay in the corpus because
they were filed with the TSE, and the interfaces show their status next to every answer:

- Pablo Marçal: registration rejected by the TSE on 11/09/2026.
- Leonardo Avalanche: withdrew on 30/09/2026, before the first round.

## 2. Ingestion

`democracia ingest` (pipeline version `1.3.0`) runs three stages per plan and skips a plan when
neither its PDF hash nor the pipeline version changed.

**Extraction** (`ingestion/extract.py`). `pymupdf4llm` converts each page to Markdown, keeping
1-indexed page numbers and Markdown tables, with Portuguese OCR (`por`, 300 dpi) for image
content. A page that still yields fewer than 200 characters is re-read with a full-page
Tesseract OCR pass; the OCR text replaces the layout text only when it is longer and passes a
readability check, so recognition noise from decorative pages is not indexed.

**Cleaning** (`ingestion/clean.py`). NFKC normalization and non-breaking space folding; text
found inside pictures is kept only if it reads as language; words split across lines are
rejoined unless the hyphenated form appears inline elsewhere in the same plan (separating
"educa-ção" from "salário-mínimo"); ligatures broken by emphasis markers are repaired; lines
repeated on at least 30% of the pages (minimum five) and standalone page numbers are removed as
headers and footers.

**Structure** (`ingestion/structure.py`). Pages are segmented into typed blocks (`paragraph`,
`list`, `table`) with a section path built from Markdown headings and from inferred headings
(upper-case lines, short lines ending in a colon, "EIXO 1"/"TEMA 2" patterns). Deep headings
written as full sentences are treated as content, titles broken across lines are rejoined, and
table-of-contents sections are detected and do not leak into the section path.

## 3. Chunking

`indexing/chunking.py` builds chunks measured in `bge-m3` tokens:

- Consecutive paragraph and list blocks of the same section are grouped up to 500 tokens, so a
  bulleted list stays with its introduction instead of becoming one chunk per item.
- A group above the 600-token maximum is split per block: lists by item, paragraphs by sliding
  windows with 12% overlap.
- Tables are chunked on their own and split by rows with the header repeated.
- Text or list chunks under 35 tokens are merged into a neighbor of the same section; chunks
  without readable language are dropped.
- The embedded text carries a contextual prefix, `[ballot name | section path]`, while the
  stored text (used by BM25, the reranker, the prompt and citation verification) is the plan
  text only.
- Chunk IDs are derived from candidate, page, section and text, so re-indexing an unchanged
  plan keeps its IDs.

The current index holds 1,616 chunks for the 14 plans.

## 4. Retrieval

Retrieval runs independently for each target candidate, so a long plan cannot crowd out a short
one. When a multi-candidate question names specific candidates (name, ballot name or alias), the
search is restricted to them.

1. **Dense search:** `BAAI/bge-m3` embeddings in ChromaDB (cosine), top 15 per candidate.
2. **Lexical search:** BM25 (`rank-bm25`, Okapi) over accent- and case-normalized Portuguese
   tokens without stopwords, top 15 per candidate.
3. **Fusion:** Reciprocal Rank Fusion with `k = 60`:

   $$\mathrm{RRF}(d) = \sum_{r \in \{\text{dense},\,\text{bm25}\}} \frac{1}{60 + \mathrm{rank}_r(d)}$$

4. **Filtering:** chunks that are tables of contents are removed before reranking.
5. **Reranking:** `BAAI/bge-reranker-v2-m3` cross-encoder (max length 1,024 tokens) scores
   each (question, chunk) pair; the top 4 chunks per candidate are kept.

## 5. Relevance gate

A retrieved chunk is passed to the LLM only if its cross-encoder score is at least `0.077`. A
candidate with no passing chunk is dropped from the answer; if every candidate is dropped, the
system abstains with code `below_relevance_gate` without calling the LLM.

The gate applies to the chat only; the comparator does not use it (section 9). The threshold is
calibrated by `retrieval/gate.py` from the best reranker score of each golden set question:
answerable questions should pass and `not_addressed` questions (traps) should be blocked. Candidate thresholds are the midpoints between consecutive observed scores, and the one
maximizing balanced accuracy is selected:

$$\mathrm{BA}(t) = \tfrac{1}{2}\left(\frac{|\{\text{answerable}: s \ge t\}|}{|\text{answerable}|} + \frac{|\{\text{traps}: s < t\}|}{|\text{traps}|}\right)$$

Ties go to the lowest threshold, which minimizes false abstentions. Balanced accuracy weighs
both error types equally regardless of class sizes; F1 would depend on which class is treated as
positive and on the 2:1 ratio of answerable questions to traps in the golden set.

## 6. Generation

**Query rewriting.** In the web API and the Streamlit chat, a follow-up question is rewritten
into a self-contained question using the last turns of the conversation. A rewrite that is not a
single bounded question is discarded in favor of the original text.

**Answering.** For each candidate that passed the gate, one LLM call receives the candidate's
passing chunks with their IDs and must return JSON matching the `GeneratedAnswer` schema: either
`no_base: true` or one to three statements, each with at least one citation made of a `chunk_id`
and a `literal_excerpt` copied from that chunk. Generation is local through Ollama with
temperature 0, a fixed seed and an 8,192-token context. The chat and the offline comparator use
`qwen2.5:7b-instruct`; `qwen2.5:3b-instruct` is evaluated as a faster alternative. An output that fails schema validation is
requested once more.

**Time budget.** Each `/api/chat` request has a 150-second budget. Once it is spent, no new LLM
call starts; candidates not reached are reported as skipped, and if nothing was verified the
answer abstains with `time_budget_exceeded`.

## 7. Post-generation checks

Every statement goes through the following filters, in order. Each discarded statement is
counted under a reason code that the interfaces display.

| Reason code | Rule |
|---|---|
| `unverified_citation` | No citation of the statement is found literally in the cited chunk (section 8). |
| `unsupported_number` | The statement contains a quantity or a numbered identifier ("BR-163", "6x1") that does not appear in its cited excerpts; the rest of the chunk does not count. Numbers are parsed in PT-BR format ("1,500" reads as either 1.5 or 1500), scale words ("10 mil", "1,5 bi", "um milhão") are applied, and spelled-out numbers ("seiscentas", "duzentas e cinquenta mil"), multipliers ("dobrar", "pela metade") and uppercase Roman numerals ("Fase II") are recognized. Identifiers are compared without separators ("BR 364", "BR/364" and "BR-364" are the same) and a bare prefix ("PL", "BR") does not support a numbered one. |
| `unsupported_statement` | The cited excerpts do not back the statement, judged lexically without an NLI model: less than 40% of the statement's content words (after the candidate name and opening verb) appear in the excerpts, allowing inflection ("ampliação"/"ampliar") and acronyms ("UBS"/"Unidades Básicas de Saúde"); or the statement negates what the excerpts affirm or affirms what they negate ("não", "contra", "rejeita"); or it puts the opposite policy verb on the same object ("reduzir" for "ampliar", "manter" for "revogar"). |
| `topic_drift` | The cosine similarity between the question and the statement (bge-m3) is below 0.42; a statement very close to its own excerpt (similarity of at least 0.70) gets a 0.08 tolerance. Applied when the caller supplies an embedder: web API, Streamlit, comparator and evaluation, but not the CLI `ask` command. |
| `cross_attribution` | The statement names a different candidate as the source of the proposal: the name or alias opens the statement (also behind markup or a colon, "**Lula** propõe", "Lula: propõe"), is followed by a proposal verb ("como Bolsonaro defende") or follows an attribution lead ("Segundo Lula,"). A name mentioned in passing ("no governo Lula") does not count. |
| `duplicate` | The statement repeats another statement of the same candidate after normalization. |

If no statement survives, the answer abstains with one of these codes:

| Abstain code | Meaning |
|---|---|
| `below_relevance_gate` | No chunk of any target candidate passed the gate; the LLM was not called. |
| `model_found_no_basis` | The model returned `no_base` for every candidate. |
| `invalid_model_output` | The model output never matched the schema. |
| `no_verified_statements` | The model produced statements, but all were discarded by the filters. |
| `time_budget_exceeded` | The request budget ran out before any statement was verified. |

## 8. Literal citation verification

`generation/verify.py` accepts a citation only if its excerpt is an exact substring of the cited
chunk after normalization:

- Normalization folds case, accents, quote, dash and hyphen variants, Cyrillic and Greek
  look-alike letters, Markdown emphasis, HTML tags, footnote markers, soft hyphens, line-break
  hyphenation and whitespace around punctuation. Words, digits and their order are preserved;
  emphasis inside a word ("**sub**financiamento") joins the word instead of splitting it.
- List items (bullets and numbered items), the body under a heading line and table cell
  separators act as barriers, so a match cannot join two list items, a heading with its
  paragraph, or two cells into a new phrase. A mid-line dash is punctuation, not a bullet.
- The excerpt must have at least 20 characters after trimming edge punctuation.
- The match must start and end on word boundaries, so truncated prefixes ("des-", "in-"),
  partial words and partial numbers ("500.000" inside "1.500.000", "3" cut from "3,5%") are
  rejected.
- Markdown tables are also matched row by row in the "header: cell" form the prompt shows to
  the model, so an excerpt copied from a table row can be found.
- There is no fuzzy matching: altered wording, flipped verbs and changed figures are rejected.

When a citation is accepted, the excerpt shown to the user is replaced by the matching span of
the source text, with markup and line breaks removed and the same punctuation spacing as
matching ("Ferrogrão; adotar", not "Ferrogrão ; adotar"). What the user reads as a quote is therefore always text from the plan, not text
produced by the model.

**Limits.** Verification proves that the excerpt exists in the plan, on the page and section
shown. It does not prove that the statement written by the model is entailed by the excerpt:
there is no natural language inference check. The number filter catches invented or altered
figures and the `unsupported_statement` check catches statements that share little wording with
their excerpts, flip a negation or swap a policy verb for its opposite, but both are lexical: a
statement can still overstate, generalize or shift the meaning of a correctly quoted excerpt
with words that do appear in it, and a faithful abstraction worded differently from its excerpt
can be dropped. Users are told to check the cited source.

## 9. Thematic comparator

`democracia build-comparisons` precomputes one cell per theme and candidate: the 15 themes in
`config/themes.yaml` other than `others`, for each of the 14 candidates. Each cell has its own
extraction path in `comparator/extraction.py`, separate from the chat's `answer()` function:

- **Retrieval:** one hybrid search per retrieval query (the theme name, its description and
  keyword groups of four keywords). Each query contributes its own top 15 chunks for the
  candidate; the union is reranked against the theme's topic anchor and the top 4 chunks are
  sent to the model.
- **Question:** a short question built from the candidate's ballot name and the theme name,
  with the theme description given as scope.
- **Attempts:** up to two. When the first attempt yields no verified statement, the second reads
  the next chunks of the pool, keyword-matching ones first.
- **Output:** JSON with the statements field before `no_base`, so the model is not steered into
  abstaining before it extracts anything.
- **Filters:** literal verification, number and attribution checks and duplicate removal, as in
  the chat, plus topic drift anchored on the theme keywords and description (threshold 0.40,
  without the excerpt margin), a statement form check (the statement must open with the ballot
  name and one of five neutral verbs: "propõe", "defende", "pretende", "prevê", "se compromete
  a") and removal of statements that rest only on accounts of past actions.
- **Relevance gate:** none by default. `comparator_gate_threshold` is `None`, so every non-empty
  pool is sent to the model; the chat gate of section 5 is not applied.

Up to three verified statements are kept per cell. Each cell records a status: `covered`, or
the reason it is empty: `model_found_no_basis`, `no_verified_statements`, `invalid_model_output`,
or `below_relevance_gate` when retrieval returns no chunk. The interface can therefore tell "no
proposal found in the plan" from "proposals found but not verifiable".

Each theme file stores a fingerprint of the indexed chunk IDs and a build key. The key hashes
the theme queries, scope and topic anchors; the model, prompt version, sampling temperature,
seed and context size (`num_ctx`); the thresholds, retrieval parameters and embedding and
reranker models; the statement and past-action verb lists; a hash of the guardrail modules'
source code; a hash of the retrieval files (chunks, BM25 index and vector store); and the
candidate list. A file is rebuilt when either the fingerprint or the key changes and skipped
otherwise.

A build restricted to some cells (`cells`) merges them into the theme's current file. When the
existing complete file is stale it is left untouched: the new cells accumulate in
`{theme}.partial.json` instead, flagged `"partial": true`, and later restricted builds add to
that file as long as its fingerprint and build key stay current. Partial files are never
served; a build that writes the theme file removes the partial sibling.

The API serves a theme through `/api/comparisons/{theme}`. A file built on another index
fingerprint is not served: the endpoint answers 503 so the interface can ask for a rebuild
instead of showing cells that cite chunks the index no longer holds. The response carries a
`missing_candidates` field listing the candidates absent from the file. Comparison, chat and
game-answer endpoints are rate limited per client; exceeding the limit returns 429 (see the
README for the settings).

## 10. Guessing game

`democracia build-game` builds the "De quem é essa proposta?" question bank offline from the
indexed chunks, with no LLM involved:

- Tables and sections that are not proposals (diagnoses, presentations, letters) are skipped.
- Each chunk is split into blocks; blocks that are headings, markup, truncated, glued slide
  labels or style templates are rejected.
- **Identity masking as a filter:** a block in which the entity masker would replace a candidate
  name, alias, party name, party acronym or ballot number (in an electoral context) is rejected
  rather than shown with placeholders.
- **Denylist:** `config/game_denylist.yaml` rejects blocks with terms that reveal the author
  even without names: self-references ("nosso governo", "quando fui governador"), running
  mates, home states, signature programs and slogans, globally and per candidate.
- The excerpt is the run of consecutive eligible blocks with the most proposal markers
  (infinitive or future-tense action verbs, action nouns), with at least 18 words and grown
  up to about 700 characters.
- Themes are assigned by whole-word keyword matching from `config/themes.yaml`, weighting the
  deepest section heading.
- Each candidate gets up to 12 questions (`DEFAULT_MAX_PER_CANDIDATE` in
  `game/build_questions.py`), fewer when its plan yields fewer eligible excerpts, chosen across
  themes. The committed bank (`data/game/questions.json`, 150 questions) holds between 4 and 12
  questions per candidate, so pool sizes differ. A round picks a candidate uniformly, then one of
  its remaining questions, so a plan with a small pool is not less likely to be the answer. A game
  draws 10 distinct questions in total; a candidate can appear more than once across rounds, and
  later rounds cannot be solved by elimination.

## 11. Evaluation

### 11.1 Golden set

`eval/golden_set_v2.jsonl` has 94 questions written from the PDFs:

| Type | Count | Content |
|---|---:|---|
| `answerable` | 56 | 4 per candidate, each with the expected page range and a key excerpt of 40 to 200 characters. |
| `not_addressed` | 28 | 2 per candidate: topics absent from that plan but present in at least one other plan, so the traps are plausible. |
| `comparative` | 10 | Multi-candidate questions, each listing the plans that address the topic. |

`eval/validate_golden_set.py` checks every item against the PDFs and the index: key excerpts
must appear on the stated pages (which cannot be table-of-contents pages) and in an indexed
chunk; trap keywords must be absent from the candidate's plan and present in every plan listed
as addressing the topic; for comparative items, the listed plans must be exactly the plans
containing the keywords. Trap absence and comparative coverage are therefore verified by keyword
matching, not by reading every plan in full.

### 11.2 Retrieval metrics

`eval/run_retrieval_eval.py` runs four configurations (dense, BM25, hybrid RRF, hybrid RRF with
reranking), restricted to the question's candidate.

- **Hit:** a retrieved chunk is a hit for an answerable question if it belongs to the question's
  candidate and its normalized text contains the key excerpt. Page-overlap hits are reported
  apart as Page Recall@5.
- **Recall@k (k = 3, 5, 10):** fraction of answerable questions with at least one hit among the
  top k chunks.
- **MRR:** mean of 1 / rank of the first hit, 0 when no hit is retrieved in the top 10.
- **nDCG@10:** binary-relevance nDCG over the top 10 chunks.

The report also contains a per-candidate breakdown and the gate calibration of section 5: the
calibrated threshold, the configured threshold with its pass and block rates, a two-fold
held-out check and a threshold sweep. The `--chunk-sizes` option rebuilds isolated indexes to
compare chunk sizes.

### 11.3 Generation metrics

`eval/run_generation_eval.py` runs the full answer pipeline for a given model and reports:

- **Valid citation rate:** over the statements generated for answerable questions, the share
  not discarded as `unverified_citation`. Generated statements are the kept ones plus all
  discards, so the rate is measured before the topic drift, attribution and duplicate filters
  affect the count.
- **Correct abstention:** share of trap questions on which the system abstains.
- **False abstention:** share of answerable questions on which the system abstains.
- **Discard reasons:** count of discarded statements per reason code, over all questions.
- **Comparative coverage:** for each comparative question, asked to all candidates, the covered
  candidates are those whose chunks back at least one verified statement; coverage is
  |covered ∩ expected| / |expected|, with missing and unexpected candidates listed. The report
  gives the mean coverage and the comparative abstention rate.
- **Runtime:** LLM calls, invalid JSON responses, median and p90 latency of single-candidate
  questions.

Reference targets are a valid citation rate of at least 85%, correct abstention of at least 80%
and false abstention of at most 15%. The script writes a Markdown report and a per-question JSON
file to `eval/reports/`, stamped with date, commit and configuration.

### 11.4 Limitations

- The golden set is small: four answerable questions and two traps per candidate. Differences of
  one or two questions move per-candidate rates by 25 to 50 points.
- The gate threshold is calibrated on the same questions used to report gate performance, so the
  reported pass and block rates are optimistic; the two-fold held-out check uses halves of 28
  answerable questions and 14 traps.
- Questions were written and checked by one author with automated validation; there is no
  inter-annotator agreement.
- The valid citation rate measures literal grounding of excerpts, not the faithfulness of the
  statement to the excerpt (section 8).
- Expected coverage for comparative questions comes from keyword matching, which can miss plans
  that address a topic with other words.

## 12. Neutrality

- Retrieval allocates the same number of chunks to every candidate, and candidates are listed in
  alphabetical order of ballot name in answers and interfaces.
- The prompts forbid opinions and outside knowledge; the system does not rank proposals or
  recommend a vote.
- Every statement shows its candidate, page, section and the quoted source span.
- The comparator and the game are precomputed offline, so every user sees the same content.

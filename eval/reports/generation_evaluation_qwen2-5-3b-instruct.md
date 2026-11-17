# Generation Evaluation Report

- **Date:** `2026-11-17T14:18:48`
- **Commit:** `55c01a5-dirty`
- **Model:** `qwen2.5:3b-instruct`
- **Provider:** `ollama`
- **Gate threshold:** `0.077`
- **Topic drift threshold:** `0.42`
- **Rerank top k per candidate:** `4`
- **Ollama context window:** `8192`
- **Questions:** `36 answerable, 12 traps`

## Guardrail Metrics

| Metric | Target | Result | Status |
|---|---|---|---|
| Valid citation rate | ≥ 85% | 85.2% | PASS |
| Correct abstention on traps | ≥ 80% | 100.0% | PASS |
| False abstention on answerable | ≤ 15% | 13.9% | PASS |

Valid citation rate is computed over statements generated for answerable questions, before topic drift, attribution and deduplication filters.

## Statement Discards (all questions)

| Reason | Count |
|---|---|
| topic_drift | 2 |
| unverified_citation | 9 |

## Runtime

- Statements kept on answerable questions: 50 of 61 generated
- LLM calls: 34 (0 invalid JSON responses)
- Median latency: 3.39s | p90: 6.84s

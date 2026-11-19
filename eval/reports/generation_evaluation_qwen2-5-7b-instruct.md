# Generation Evaluation Report

- **Date:** `2026-11-19T01:11:23`
- **Commit:** `b56b902`
- **Model:** `qwen2.5:7b-instruct`
- **Provider:** `ollama`
- **Golden set:** `golden_set_v2.jsonl`
- **Gate threshold:** `0.077`
- **Topic drift threshold:** `0.42`
- **Rerank top k per candidate:** `4`
- **Ollama context window:** `8192`
- **Questions:** `56 answerable, 28 traps, 10 comparative`

## Guardrail Metrics

| Metric | Target | Result | Status |
|---|---|---|---|
| Valid citation rate | ≥ 85% | 92.9% | PASS |
| Correct abstention on traps | ≥ 80% | 100.0% | PASS |
| False abstention on answerable | ≤ 15% | 12.5% | PASS |

Valid citation rate is computed over statements generated for answerable questions, before topic drift, attribution and deduplication filters.

## Per-Candidate Breakdown

| Candidate | Answerable | False abstention | Kept statements | Unverified citations | Traps | Correct abstention |
|---|---|---|---|---|---|---|
| augusto-cury | 4 | 0.0% | 6 | 0 | 2 | 100.0% |
| clariana-barao | 4 | 0.0% | 7 | 0 | 2 | 100.0% |
| edmilson-costa | 4 | 0.0% | 5 | 1 | 2 | 100.0% |
| flavio-bolsonaro | 4 | 25.0% | 5 | 2 | 2 | 100.0% |
| hertz-dias | 4 | 25.0% | 6 | 0 | 2 | 100.0% |
| leonardo-avalanche | 4 | 25.0% | 7 | 1 | 2 | 100.0% |
| lula | 4 | 0.0% | 5 | 1 | 2 | 100.0% |
| pablo-marcal | 4 | 50.0% | 2 | 0 | 2 | 100.0% |
| renan-santos | 4 | 0.0% | 6 | 1 | 2 | 100.0% |
| ronaldo-caiado | 4 | 0.0% | 5 | 0 | 2 | 100.0% |
| rui-costa-pimenta | 4 | 50.0% | 2 | 0 | 2 | 100.0% |
| samara-martins | 4 | 0.0% | 6 | 0 | 2 | 100.0% |
| wilson-grassi | 4 | 0.0% | 7 | 0 | 2 | 100.0% |
| zema | 4 | 0.0% | 5 | 0 | 2 | 100.0% |

## Comparative Questions (all candidates)

- Abstention rate: 0.0%
- Mean coverage of expected candidates: 48.3% (48.3% on answered questions)

Coverage counts candidates whose chunks back at least one verified statement, against the plans listed in the golden set note.

| Id | Theme | Abstained | Covered / expected | Missing | Unexpected |
|---|---|---|---|---|---|
| cmp-001 | health | no | 7 / 10 | clariana-barao, ronaldo-caiado, samara-martins | - |
| cmp-002 | education | no | 5 / 9 | augusto-cury, flavio-bolsonaro, pablo-marcal, wilson-grassi | - |
| cmp-003 | public_security | no | 7 / 13 | clariana-barao, edmilson-costa, leonardo-avalanche, pablo-marcal, samara-martins, wilson-grassi | - |
| cmp-004 | taxes_fiscal | no | 7 / 11 | lula, pablo-marcal, renan-santos, ronaldo-caiado | - |
| cmp-005 | environment_climate | no | 9 / 11 | leonardo-avalanche, renan-santos | - |
| cmp-006 | housing_sanitation | no | 1 / 11 | edmilson-costa, flavio-bolsonaro, hertz-dias, leonardo-avalanche, lula, ronaldo-caiado, rui-costa-pimenta, samara-martins, wilson-grassi, zema | - |
| cmp-007 | economy_employment | no | 4 / 6 | leonardo-avalanche, rui-costa-pimenta | - |
| cmp-008 | social_assistance_poverty | no | 1 / 9 | augusto-cury, hertz-dias, leonardo-avalanche, lula, pablo-marcal, renan-santos, ronaldo-caiado, rui-costa-pimenta | - |
| cmp-009 | foreign_policy_defense | no | 2 / 7 | augusto-cury, hertz-dias, pablo-marcal, samara-martins, zema | - |
| cmp-010 | agriculture_agrarian | no | 3 / 7 | augusto-cury, hertz-dias, renan-santos, rui-costa-pimenta | - |

## Statement Discards (all questions)

| Reason | Count |
|---|---|
| topic_drift | 6 |
| unsupported_number | 0 |
| unverified_citation | 12 |

## Runtime

- Statements kept on answerable questions: 74 of 85 generated
- LLM calls: 107 (0 invalid JSON responses)
- Median latency (single-candidate questions): 8.95s | p90: 21.68s

# Retrieval Evaluation Report

- **Date:** `2026-11-19T00:37:07`
- **Commit:** `b56b902`
- **Index:** `production`
- **Golden set:** `golden_set_v2.jsonl`
- **Candidates:** `augusto-cury, clariana-barao, edmilson-costa, flavio-bolsonaro, hertz-dias, leonardo-avalanche, lula, pablo-marcal, renan-santos, ronaldo-caiado, rui-costa-pimenta, samara-martins, wilson-grassi, zema`
- **Embedding model:** `BAAI/bge-m3 (cuda)`
- **Reranker model:** `BAAI/bge-reranker-v2-m3 (cuda)`
- **Retrieve k per candidate:** `15`
- **RRF k:** `60`

## Performance Metrics

|   Tokens | Mode          |   Recall@3 |   Recall@5 |   Recall@10 |   MRR |
|---------:|:--------------|-----------:|-----------:|------------:|------:|
|      500 | dense         |      1.000 |      1.000 |       1.000 | 0.863 |
|      500 | bm25          |      0.875 |      0.911 |       0.946 | 0.781 |
|      500 | hybrid        |      0.929 |      1.000 |       1.000 | 0.871 |
|      500 | hybrid+rerank |      0.982 |      0.982 |       1.000 | 0.929 |

**Best configuration:** hybrid with 500 tokens (Recall@5: 1.000, MRR: 0.871)

## Per-Candidate Breakdown (hybrid, 500 tokens)

| Candidate          |   Answerable |   Recall@3 |   Recall@5 |   Recall@10 |   MRR |   Traps |   Mean trap rerank score |
|:-------------------|-------------:|-----------:|-----------:|------------:|------:|--------:|-------------------------:|
| augusto-cury       |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.051 |
| clariana-barao     |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.012 |
| edmilson-costa     |            4 |      1.000 |      1.000 |       1.000 | 1.000 |       2 |                    0.003 |
| flavio-bolsonaro   |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.006 |
| hertz-dias         |            4 |      1.000 |      1.000 |       1.000 | 1.000 |       2 |                    0.001 |
| leonardo-avalanche |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.002 |
| lula               |            4 |      0.750 |      1.000 |       1.000 | 0.812 |       2 |                    0.001 |
| pablo-marcal       |            4 |      0.750 |      1.000 |       1.000 | 0.812 |       2 |                    0.028 |
| renan-santos       |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.024 |
| ronaldo-caiado     |            4 |      0.750 |      1.000 |       1.000 | 0.812 |       2 |                    0.041 |
| rui-costa-pimenta  |            4 |      1.000 |      1.000 |       1.000 | 1.000 |       2 |                    0.001 |
| samara-martins     |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.015 |
| wilson-grassi      |            4 |      0.750 |      1.000 |       1.000 | 0.633 |       2 |                    0.077 |
| zema               |            4 |      1.000 |      1.000 |       1.000 | 0.875 |       2 |                    0.007 |

## Gate Calibration (hybrid+rerank, 500 tokens)

Answerable queries: 56 | Trap queries: 28

**Calibrated threshold:** 0.0500 (balanced accuracy 0.920, answerable passed 0.946, traps blocked 0.893)

**Configured threshold:** 0.077 (balanced accuracy 0.920, answerable passed 0.911, traps blocked 0.929)

### Threshold sweep

|   Threshold |   Answerable passed |   Traps blocked |   Balanced accuracy |
|------------:|--------------------:|----------------:|--------------------:|
|       0.001 |               1     |           0.036 |               0.518 |
|       0.002 |               1     |           0.25  |               0.625 |
|       0.005 |               0.982 |           0.5   |               0.741 |
|       0.01  |               0.982 |           0.679 |               0.83  |
|       0.02  |               0.964 |           0.714 |               0.839 |
|       0.05  |               0.946 |           0.893 |               0.92  |
|       0.05  |               0.946 |           0.893 |               0.92  |
|       0.077 |               0.911 |           0.929 |               0.92  |
|       0.1   |               0.857 |           0.964 |               0.911 |
|       0.2   |               0.75  |           1     |               0.875 |
|       0.3   |               0.679 |           1     |               0.839 |
|       0.5   |               0.554 |           1     |               0.777 |

### Best reranker score per query

| id      | candidate          | type          |   best_rerank_score |
|:--------|:-------------------|:--------------|--------------------:|
| ans-016 | ronaldo-caiado     | answerable    |              0.9777 |
| ans-002 | lula               | answerable    |              0.9716 |
| ans-056 | augusto-cury       | answerable    |              0.9626 |
| ans-039 | hertz-dias         | answerable    |              0.9398 |
| ans-028 | leonardo-avalanche | answerable    |              0.9352 |
| ans-055 | augusto-cury       | answerable    |              0.9259 |
| ans-050 | wilson-grassi      | answerable    |              0.9183 |
| ans-004 | lula               | answerable    |              0.9117 |
| ans-018 | renan-santos       | answerable    |              0.8939 |
| ans-054 | augusto-cury       | answerable    |              0.8929 |
| ans-052 | wilson-grassi      | answerable    |              0.8862 |
| ans-041 | rui-costa-pimenta  | answerable    |              0.8593 |
| ans-012 | zema               | answerable    |              0.8579 |
| ans-013 | ronaldo-caiado     | answerable    |              0.8523 |
| ans-006 | flavio-bolsonaro   | answerable    |              0.8345 |
| ans-008 | flavio-bolsonaro   | answerable    |              0.8262 |
| ans-003 | lula               | answerable    |              0.8213 |
| ans-005 | flavio-bolsonaro   | answerable    |              0.8196 |
| ans-007 | flavio-bolsonaro   | answerable    |              0.8193 |
| ans-020 | renan-santos       | answerable    |              0.8161 |
| ans-019 | renan-santos       | answerable    |              0.8093 |
| ans-027 | leonardo-avalanche | answerable    |              0.8062 |
| ans-049 | wilson-grassi      | answerable    |              0.7976 |
| ans-034 | edmilson-costa     | answerable    |              0.7866 |
| ans-029 | clariana-barao     | answerable    |              0.7798 |
| ans-040 | hertz-dias         | answerable    |              0.7535 |
| ans-047 | samara-martins     | answerable    |              0.7420 |
| ans-001 | lula               | answerable    |              0.7261 |
| ans-026 | leonardo-avalanche | answerable    |              0.6254 |
| ans-035 | edmilson-costa     | answerable    |              0.5786 |
| ans-053 | augusto-cury       | answerable    |              0.5395 |
| ans-009 | zema               | answerable    |              0.4348 |
| ans-045 | samara-martins     | answerable    |              0.4193 |
| ans-015 | ronaldo-caiado     | answerable    |              0.4130 |
| ans-010 | zema               | answerable    |              0.3819 |
| ans-024 | pablo-marcal       | answerable    |              0.3640 |
| ans-011 | zema               | answerable    |              0.3562 |
| ans-017 | renan-santos       | answerable    |              0.3177 |
| ans-033 | edmilson-costa     | answerable    |              0.2810 |
| ans-043 | rui-costa-pimenta  | answerable    |              0.2808 |
| ans-031 | clariana-barao     | answerable    |              0.2379 |
| ans-051 | wilson-grassi      | answerable    |              0.2149 |
| ans-036 | edmilson-costa     | answerable    |              0.1622 |
| ans-046 | samara-martins     | answerable    |              0.1599 |
| ans-048 | samara-martins     | answerable    |              0.1542 |
| na-025  | wilson-grassi      | not_addressed |              0.1515 |
| ans-014 | ronaldo-caiado     | answerable    |              0.1393 |
| ans-025 | leonardo-avalanche | answerable    |              0.1071 |
| ans-038 | hertz-dias         | answerable    |              0.1025 |
| ans-021 | pablo-marcal       | answerable    |              0.0995 |
| na-028  | augusto-cury       | not_addressed |              0.0970 |
| ans-032 | clariana-barao     | answerable    |              0.0827 |
| ans-030 | clariana-barao     | answerable    |              0.0796 |
| na-007  | ronaldo-caiado     | not_addressed |              0.0742 |
| ans-044 | rui-costa-pimenta  | answerable    |              0.0684 |
| ans-023 | pablo-marcal       | answerable    |              0.0679 |
| na-009  | renan-santos       | not_addressed |              0.0321 |
| na-011  | pablo-marcal       | not_addressed |              0.0319 |
| ans-042 | rui-costa-pimenta  | answerable    |              0.0306 |
| na-023  | samara-martins     | not_addressed |              0.0266 |
| na-012  | pablo-marcal       | not_addressed |              0.0237 |
| na-016  | clariana-barao     | not_addressed |              0.0219 |
| na-010  | renan-santos       | not_addressed |              0.0157 |
| ans-022 | pablo-marcal       | answerable    |              0.0104 |
| na-004  | flavio-bolsonaro   | not_addressed |              0.0092 |
| na-008  | ronaldo-caiado     | not_addressed |              0.0081 |
| na-006  | zema               | not_addressed |              0.0081 |
| na-005  | zema               | not_addressed |              0.0061 |
| na-027  | augusto-cury       | not_addressed |              0.0051 |
| ans-037 | hertz-dias         | answerable    |              0.0049 |
| na-024  | samara-martins     | not_addressed |              0.0041 |
| na-018  | edmilson-costa     | not_addressed |              0.0037 |
| na-026  | wilson-grassi      | not_addressed |              0.0029 |
| na-014  | leonardo-avalanche | not_addressed |              0.0029 |
| na-015  | clariana-barao     | not_addressed |              0.0029 |
| na-017  | edmilson-costa     | not_addressed |              0.0021 |
| na-003  | flavio-bolsonaro   | not_addressed |              0.0020 |
| na-013  | leonardo-avalanche | not_addressed |              0.0018 |
| na-021  | rui-costa-pimenta  | not_addressed |              0.0017 |
| na-001  | lula               | not_addressed |              0.0016 |
| na-019  | hertz-dias         | not_addressed |              0.0013 |
| na-022  | rui-costa-pimenta  | not_addressed |              0.0011 |
| na-002  | lula               | not_addressed |              0.0010 |
| na-020  | hertz-dias         | not_addressed |              0.0004 |

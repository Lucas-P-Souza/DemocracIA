# Retrieval Evaluation Report

- **Date:** `2026-11-17T14:16:03`
- **Commit:** `55c01a5`
- **Index:** `production`
- **Candidates:** `flavio-bolsonaro, lula, zema`
- **Embedding model:** `BAAI/bge-m3 (cuda)`
- **Reranker model:** `BAAI/bge-reranker-v2-m3 (cuda)`
- **Retrieve k per candidate:** `15`
- **RRF k:** `60`

## Performance Metrics

|   Tokens | Mode          |   Recall@3 |   Recall@5 |   Recall@10 |   MRR |
|---------:|:--------------|-----------:|-----------:|------------:|------:|
|      500 | dense         |      0.889 |      0.889 |       0.889 | 0.843 |
|      500 | bm25          |      0.889 |      0.917 |       0.917 | 0.817 |
|      500 | hybrid        |      0.917 |      0.917 |       0.917 | 0.875 |
|      500 | hybrid+rerank |      0.889 |      0.917 |       0.917 | 0.881 |

**Best configuration:** hybrid+rerank with 500 tokens (Recall@5: 0.917, MRR: 0.881)

## Gate Calibration (hybrid+rerank, 500 tokens)

Answerable queries: 36 | Trap queries: 12

**Calibrated threshold:** 0.0771 (balanced accuracy 0.972, answerable passed 0.944, traps blocked 1.000)

**Configured threshold:** 0.077 (balanced accuracy 0.972, answerable passed 0.944, traps blocked 1.000)

### Threshold sweep

|   Threshold |   Answerable passed |   Traps blocked |   Balanced accuracy |
|------------:|--------------------:|----------------:|--------------------:|
|      0.001  |               1     |           0.333 |               0.667 |
|      0.002  |               1     |           0.333 |               0.667 |
|      0.005  |               1     |           0.583 |               0.792 |
|      0.01   |               1     |           0.833 |               0.917 |
|      0.02   |               1     |           0.833 |               0.917 |
|      0.05   |               0.972 |           0.917 |               0.944 |
|      0.077  |               0.944 |           1     |               0.972 |
|      0.0771 |               0.944 |           1     |               0.972 |
|      0.1    |               0.917 |           1     |               0.958 |
|      0.2    |               0.889 |           1     |               0.944 |
|      0.3    |               0.889 |           1     |               0.944 |
|      0.5    |               0.833 |           1     |               0.917 |

### Best reranker score per query

| id   | tipo       |   best_rerank_score |
|:-----|:-----------|--------------------:|
| q048 | resposta   |              0.9970 |
| q026 | resposta   |              0.9962 |
| q011 | resposta   |              0.9928 |
| q009 | resposta   |              0.9891 |
| q029 | resposta   |              0.9880 |
| q041 | resposta   |              0.9840 |
| q050 | resposta   |              0.9752 |
| q045 | resposta   |              0.9729 |
| q022 | resposta   |              0.9697 |
| q012 | resposta   |              0.9649 |
| q023 | resposta   |              0.9608 |
| q049 | resposta   |              0.9604 |
| q030 | resposta   |              0.9371 |
| q005 | resposta   |              0.9308 |
| q001 | resposta   |              0.9143 |
| q010 | resposta   |              0.9016 |
| q043 | resposta   |              0.8704 |
| q042 | resposta   |              0.8574 |
| q021 | resposta   |              0.8559 |
| q046 | resposta   |              0.8505 |
| q025 | resposta   |              0.8457 |
| q052 | resposta   |              0.7828 |
| q028 | resposta   |              0.7237 |
| q003 | resposta   |              0.7173 |
| q027 | resposta   |              0.6594 |
| q008 | resposta   |              0.5539 |
| q002 | resposta   |              0.5272 |
| q006 | resposta   |              0.5189 |
| q024 | resposta   |              0.5102 |
| q004 | resposta   |              0.5030 |
| q051 | resposta   |              0.3883 |
| q031 | resposta   |              0.3393 |
| q047 | resposta   |              0.1726 |
| q007 | resposta   |              0.0974 |
| q054 | nao_aborda |              0.0568 |
| q044 | resposta   |              0.0544 |
| q032 | resposta   |              0.0405 |
| q014 | nao_aborda |              0.0296 |
| q056 | nao_aborda |              0.0091 |
| q015 | nao_aborda |              0.0066 |
| q055 | nao_aborda |              0.0056 |
| q036 | nao_aborda |              0.0039 |
| q034 | nao_aborda |              0.0025 |
| q016 | nao_aborda |              0.0022 |
| q013 | nao_aborda |              0.0007 |
| q035 | nao_aborda |              0.0006 |
| q053 | nao_aborda |              0.0005 |
| q033 | nao_aborda |              0.0002 |

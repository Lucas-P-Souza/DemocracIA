# Generation Evaluation Benchmark Report

- **Date:** 2026-10-17T20:39:13.765552
- **Model:** `qwen2.5:7b-instruct`
- **Total Evaluated Questions:** 48
  - Answerable (`resposta`): 36
  - Trap/Not Addressed (`nao_aborda`): 12

## Guardrail and Generation Metrics

| Metric | Target | Result | Status |
|---|---|---|---|
| Valid Citation Rate | ≥ 85.0% | 100.0% | PASS |
| Correct Abstention on Traps | ≥ 80.0% | 91.7% | PASS |
| False Abstention on Answerable | ≤ 15.0% | 2.8% | PASS |
| Trap Hallucination Rate | ≤ 20.0% | 8.3% | PASS |
| Mean Latency | - | 0.86s | - |

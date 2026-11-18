# Metodologia e Arquitetura de Avaliação (DemocracIA)

Este documento detalha as decisões metodológicas, a formulação matemática dos componentes de recuperação e os critérios de validação empírica adotados no DemocracIA.

---

## 1. Corpus Eleitoral e Ingestão Estrutural

O corpus do projeto é composto pelos planos de governo oficiais protocolados no Tribunal Superior Eleitoral (TSE) para as eleições presidenciais brasileiras de 2026:
- **Luiz Inácio Lula da Silva** (PT, 13)
- **Flávio Nantes Bolsonaro** (PL, 22)
- **Romeu Zema Neto** (NOVO, 30)

### 1.1 Extração com Preservação de Proveniência
A extração é realizada via `pymupdf4llm`, dividindo os documentos por páginas (1-indexadas) e preservando a hierarquia de títulos em Markdown. Quando uma página resulta em menos de 200 caracteres úteis, o pipeline executa fallback automático de OCR via Tesseract (`por`) para garantir a captura de páginas escaneadas.

### 1.2 Chunking Estrutural com Prefixo Contextual
Diferente de segmentações cegas por contagem de caracteres, o chunking segmenta blocos tipados (`paragraph`, `list`, `table`) mantendo intactas tabelas Markdown e concatenando parágrafos de uma mesma seção até o limite alvo de tokens (`350–500 tokens`). Cada chunk recebe um prefixo contextual:
```
[Candidato | Caminho > da > Seção]
<Texto do Chunk>
```
Isso desambigua referências anafóricas durante a vetorização e recuperação densa.

---

## 2. Motor de Busca Híbrido com Reranking e Gate de Relevância

### 2.1 Recuperação Paritária por Candidato
Para evitar que candidatos com planos mais extensos monopolizem os resultados da busca semântica, a recuperação é executada de forma **independente por candidato**:
1. **Busca Densa:** Vetorização com `BAAI/bge-m3` (1024 dimensões) sobre o índice vetorial no ChromaDB com distância de cosseno.
2. **Busca Esparsa:** Tokenização e normalização linguística (NFKC, remoção de acentos, minúsculas, desifenização) processada via `BM25Okapi`.

### 2.2 Reciprocal Rank Fusion (RRF)
A fusão dos rankings denso e esparso de cada candidato é calculada por:
$$RRF(d) = \frac{1}{60 + r_{dense}(d)} + \frac{1}{60 + r_{sparse}(d)}$$

### 2.3 Reranker Cross-Encoder e Gate de Abstenção
Os candidatos recuperados são reclassificados pelo cross-encoder multilíngue `BAAI/bge-reranker-v2-m3`. Os trechos recuperados passam pelo gate de relevância calibrado:
$$\text{Score}_{rerank} \ge 0.05$$
Se nenhum chunk do candidato atingir o limiar do gate, o sistema **abstém-se programmaticamente**, sem chamar o modelo gerador, retornando:
> *"O plano de governo do candidato não aborda este tema com relevância suficiente."*

---

## 3. Guardrails de Verificação de Citações Literais

Para eliminar alucinações políticas em respostas geradas, as chamadas a LLMs exigem saída estrita tipada via Pydantic (`GeneratedAnswer`), onde cada afirmação (`Statement`) deve conter uma ou mais citações (`Citation`) com `chunk_id` e `literal_excerpt`.

### 3.1 Algoritmo de Verificação Pós-Geração (`verify_answer`)
1. **Normalização Prévia:** O trecho literal e o texto do chunk são normalizados via `textutils.normalize` (minúsculas, remoção de diacríticos e colapso de espaços em branco).
2. **Checagem de Substring Exata:** Se o trecho normalizado for uma substring exata do chunk recuperado, a citação é aprovada.
3. **Fallback Fuzzy Controlado:** Se houver pequenas variações de OCR ou tokenização, calcula-se o `partial_ratio` via `rapidfuzz`. A citação é aceita se:
   $$\text{partial\_ratio}(excerpt, chunk) \ge 92.0 \quad \text{e} \quad \text{len}(excerpt) \ge 20$$
4. **Poda e Abstenção:** Toda afirmação cuja citação não seja validada é descartada. Se nenhuma afirmação restar comprovada, o sistema gera abstenção completa.

---

## 4. Benchmark e Resultados Empíricos

### 4.1 Desempenho de Recuperação e Calibração do Gate
No benchmark sobre a primeira versão do Golden Set (36 perguntas com resposta e 12 perguntas-armadilha de temas não abordados, cobrindo 3 candidatos). Essa versão foi substituída por `eval/golden_set_v2.jsonl` (56 perguntas com resposta, 28 armadilhas plausíveis e 10 perguntas comparativas, cobrindo os 14 candidatos); os números abaixo ainda não foram medidos novamente sobre ela:

| Configuração | Recall@3 | Recall@5 | Recall@10 | MRR |
|:---|---:|---:|---:|---:|
| BM25 puro | 0.944 | 0.972 | 0.972 | 0.872 |
| BAAI/bge-m3 denso puro | 0.944 | 0.944 | 0.944 | 0.884 |
| Híbrido RRF-60 | 0.972 | 0.972 | 0.972 | 0.916 |
| **Híbrido + Cross-Encoder Rerank** | **0.944** | **0.972** | **0.972** | **0.918** |

- **Limiar Ótimo do Gate:** `0.05`
- **F1 do Gate de Abstenção:** `0.986` (Recall@5: 97.2%)

### 4.2 Guardrails de Geração (`qwen2.5:7b-instruct`)

| Métrica | Meta do Projeto | Resultado Obtido | Status |
|:---|:---:|:---:|:---:|
| **Taxa de Citações Válidas** | $\ge 85.0\%$ | **100.0%** | **PASS** |
| **Abstenção Correta em Armadilhas** | $\ge 80.0\%$ | **91.7%** | **PASS** |
| **Falsa Abstenção em Perguntas Válidas** | $\le 15.0\%$ | **2.8%** | **PASS** |
| **Taxa de Alucinação em Armadilhas** | $\le 20.0\%$ | **8.3%** | **PASS** |
| **Latência Média por Consulta** | - | **0.86s** | - |

---

## 5. Princípios de Neutralidade e Integridade Ética

1. **Paridade Arquitetural:** O retrieval aloca o mesmo orçamento de tokens e chunks para todos os candidatos.
2. **Isolamento de Julgamento de Valor:** O sistema não classifica propostas como boas ou ruins, nem recomenda voto.
3. **Transparência de Fontes:** Toda afirmação apresentada exibe badges interativos com página, candidato, partido e link direto para o DivulgaCand/TSE.
4. **Zero LLM em Tempo de Jogo:** O modo Jogo opera com dados pré-computados e mascaramento determinístico, sem risco de viés em tempo de execução.

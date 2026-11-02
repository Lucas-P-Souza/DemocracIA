# Roteiro de Gravação de Vídeo Demo (LinkedIn / Portfólio)

**Duração Alvo:** 2 minutos e 30 segundos  
**Formato:** Gravação de tela (OBS Studio) com áudio claro e janela do navegador no Streamlit (`http://localhost:8501`).

---

## 1. Pré-Gravação & Checklist Técnico

1. **Subir Serviços:**
   ```bash
   ollama serve
   cd DemocracIA
   uv run streamlit run src/democracia/app/Home.py
   ```
2. **Pré-Aquecimento de Modelos:**
   Execute uma consulta smoke no CLI para carregar os pesos na memória:
   ```bash
   uv run python -m democracia.cli ask "Quais as propostas para a saúde pública?"
   ```
3. **Perguntas Ensaiadas:**
   - *Pergunta com Resposta e Fontes:* `"Quais são as propostas para a segurança pública e combate ao crime organizado?"`
   - *Pergunta de Abstenção (Armadilha):* `"Quais são as diretrizes para exploração de minerais na Antártica e viagens lunares?"`

---

## 2. Estrutura do Roteiro (Segundo a Segundo)

### Bloco 1: O Problema e a Motivação (0:00 – 0:25)
- **Tela:** [Home.py](http://localhost:8501) com cards de candidatos e aviso de neutralidade.
- **Fala:**
  > *"Em períodos eleitorais, ler centenas de páginas de planos de governo é inviável para a maioria dos cidadãos, e perguntar para LLMs convencionais quase sempre resulta em alucinações ou viés político.
  > Para resolver isso, desenvolvi o **DemocracIA**: um motor de Civic Tech baseado em RAG avançado com verificação estrita de citações e paridade entre candidatos, processando os planos oficiais do TSE para as eleições de 2026."*

---

### Bloco 2: Arquitetura Técnica em 25 Segundos (0:25 – 0:50)
- **Tela:** Diagrama do README ou expander de detalhes técnicos.
- **Fala:**
  > *"Sob o capô, o pipeline não usa frameworks pesados ou mágicos: é 100% tipado com Pydantic e PyTorch.
  > O fluxo inclui extração layout-aware, chunking estrutural com caminhos hierárquicos, recuperação híbrida balanceada por candidato — combinando embeddings densos do BGE-M3 no ChromaDB e busca esparsa BM25 via Reciprocal Rank Fusion —, reranking por cross-encoder e um gate de relevância matemático que barra alucinações antes mesmo de chamar o LLM."*

---

### Bloco 3: Demonstração do Chatbot Factual (0:50 – 1:30)
- **Tela:** Página `1_Chatbot`.
- **Ação:**
  1. Digitar: *"Quais são as propostas para a segurança pública e combate ao crime organizado?"*
  2. Mostrar a resposta sendo gerada com os badges `[1][2]`.
  3. Expandir o painel **Fontes Verificadas**, destacando a página exata do PDF e a seção oficial.
  4. Digitar a pergunta-armadilha: *"Quais são as diretrizes para exploração mineral na Antártica?"*
- **Fala:**
  > *"Na primeira consulta, o modelo sintetiza as propostas oficiais de cada candidato e adiciona citações literais verificadas em código. Se um trecho não bater 100% com o documento original, o guardrail descarta a afirmação.
  > Já na pergunta-armadilha, o gate de relevância detecta que o tema não existe nos planos e o sistema se abstém imediatamente, sem alucinar."*

---

### Bloco 4: Comparador Temático e Jogo de Propostas (1:30 – 2:05)
- **Tela 1:** Página `2_Comparador`.
- **Ação:** Selecionar o eixo *Saúde* e comparar Lula, Flávio Bolsonaro e Romeu Zema lado a lado.
- **Fala:**
  > *"No Comparador Temático, temos matrizes pré-computadas offline por tema com classificadores neurais em PyTorch, permitindo carregar propostas oficiais lado a lado instantaneamente."*
- **Tela 2:** Página `3_Jogo`.
- **Ação:** Responder uma rodada de *"De quem é essa proposta?"*, confirmando a opção e revelando a fonte original.
- **Fala:**
  > *"E no Jogo 'De quem é essa proposta?', o usuário descobre se realmente conhece os planos através de textos mascarados com zero geração de LLM em tempo de jogo, garantindo total imparcialidade."*

---

### Bloco 5: Métricas de Engenharia e Conclusão (2:05 – 2:30)
- **Tela:** Tabela de métricas no README ou terminal com os testes rodando.
- **Fala:**
  > *"O projeto conta com mais de 60 testes unitários automatizados, com 100% de taxa de citações válidas e mais de 91% de abstenção correta em perguntas fora de escopo.
  > O código completo, os benchmarks e a documentação dos ADRs estão disponíveis no meu GitHub. Muito obrigado!"*

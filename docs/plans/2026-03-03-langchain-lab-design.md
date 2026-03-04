# LangChain Lab — Design Document

**Data:** 2026-03-03
**Objetivo:** Repositorio de estudo progressivo de LangChain e LangGraph com Ollama local.

## Decisoes

- **Provedor LLM:** Ollama (local, sem custo de API)
- **Formato:** Mix de Jupyter Notebooks (aprendizado) + scripts Python (projetos)
- **Gerenciamento:** uv + pyproject.toml
- **Estrutura:** Progressiva por modulo (01 a 07)

## Dependencias

- `langchain` (v1.x)
- `langgraph` (v1.x)
- `langchain-ollama`
- `langchain-community`
- `chromadb` (vector store para RAG)
- `jupyter`
- `langfuse` (observabilidade open-source)

**Pre-requisito externo:** Ollama instalado com modelo (ex: qwen3:8b ou mistral)

## Estrutura de Modulos

```
langchain-lab/
├── 01-fundamentos/
├── 02-rag/
├── 03-agentes/
├── 04-langgraph/
├── 05-multi-agente/
├── 06-observabilidade/
├── 07-projetos/
├── docs/plans/
├── pyproject.toml
├── .env.example
└── README.md
```

## Modulo 01 — Fundamentos do LangChain

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-hello-llm.ipynb | Conectar ao Ollama, primeira chamada, ChatOllama |
| 2 | 02-prompts.ipynb | PromptTemplate, ChatPromptTemplate, variaveis, few-shot |
| 3 | 03-chains.ipynb | LCEL (LangChain Expression Language), pipe, RunnableSequence |
| 4 | 04-output-parsers.ipynb | Parsear respostas em JSON, listas, objetos estruturados |
| 5 | 05-memoria.ipynb | ConversationBufferMemory, historico de chat |

## Modulo 02 — RAG (Retrieval Augmented Generation)

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-embeddings.ipynb | O que sao embeddings, gerar com Ollama, similaridade |
| 2 | 02-vector-store.ipynb | ChromaDB, indexar documentos, busca semantica |
| 3 | 03-rag-pipeline.ipynb | Pipeline completo: carregar docs, split, embed, retrieve, responder |
| 4 | 04-rag-avancado.ipynb | Estrategias de chunking, reranking |

## Modulo 03 — Agentes e Tools

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-tools-basico.ipynb | Definir tools customizadas com @tool |
| 2 | 02-agente-react.ipynb | Agente ReAct (raciocina, age, observa) |
| 3 | 03-agente-conversacional.ipynb | Agente com memoria de conversa |

## Modulo 04 — LangGraph

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-primeiro-grafo.ipynb | StateGraph, nodes, edges, compilar e executar |
| 2 | 02-estado.ipynb | Estado tipado com TypedDict, como nodes atualizam estado |
| 3 | 03-condicional.ipynb | add_conditional_edges, branches baseados em estado |
| 4 | 04-ciclos.ipynb | Loops e iteracao em grafos, criterios de parada |
| 5 | 05-human-in-the-loop.ipynb | Pausar para input humano, aprovacao |
| 6 | 06-memoria-e-persistencia.ipynb | Checkpointing, MemorySaver, estado persistente, memoria curto/longo prazo |
| 7 | 07-subgrafos.ipynb | Compor grafos dentro de grafos, modularizacao |

## Modulo 05 — Arquiteturas Multi-Agente

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-supervisor.ipynb | Padrao Supervisor: agente chefe roteia para especialistas |
| 2 | 02-hierarquico.ipynb | Padrao Hierarquico: supervisores de supervisores |
| 3 | 03-colaborativo.ipynb | Padrao Colaborativo: agentes pares, estado compartilhado |
| 4 | 04-plan-and-execute.ipynb | Plan-and-Execute: um planeja, outros executam |
| 5 | 05-comparacao/ | Script .py comparando arquiteturas no mesmo problema |

## Modulo 06 — Observabilidade

| # | Arquivo | O que ensina |
|---|---------|-------------|
| 1 | 01-langsmith-intro.ipynb | LangSmith: tracing de chains/agentes, latencia, tokens |
| 2 | 02-langfuse.ipynb | LangFuse (open-source, pode rodar local via Docker) |
| 3 | 03-debugging-traces.ipynb | Analisar traces para debugar agentes, gargalos |

## Modulo 07 — Projetos

| # | Pasta | Descricao |
|---|-------|-----------|
| 1 | chatbot-docs/ | Chatbot RAG com memoria sobre base de documentos |
| 2 | assistente-pesquisa/ | Agente LangGraph que pesquisa, resume e gera relatorio |

## Conteudo de Memoria (Modulo 04, notebook 06)

- Buffer Memory: ultimas N mensagens
- Summary Memory: LLM resume conversas longas
- Checkpointing no LangGraph: salvar/restaurar estado do grafo
- Memoria compartilhada: multiplos agentes acessando mesmo estado
- Persistencia: SQLite para memoria entre sessoes

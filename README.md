# LangChain Lab

Repositorio de estudo progressivo de LangChain e LangGraph com Ollama (modelos locais).

## Pre-requisitos

- **Python 3.12+**
- **Ollama** instalado ([ollama.com](https://ollama.com))
- Modelo **qwen3:8b** baixado
- Modelo de embeddings **nomic-embed-text** baixado
- **uv** como gerenciador de pacotes ([docs.astral.sh/uv](https://docs.astral.sh/uv))

## Setup

```bash
# 1. Instalar dependencias
uv sync

# 2. Configurar variaveis de ambiente
cp .env.example .env

# 3. Baixar modelos do Ollama
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

## Como executar

```bash
uv run jupyter notebook
```

## Estrutura dos modulos

| Modulo | Diretorio | Descricao |
|--------|-----------|-----------|
| 01 | `01-fundamentos/` | Fundamentos do LangChain: prompts, chains, modelos e output parsers |
| 02 | `02-rag/` | RAG (Retrieval-Augmented Generation) com ChromaDB e documentos locais |
| 03 | `03-agentes/` | Agentes com tools, ReAct e integracoes externas |
| 04 | `04-langgraph/` | LangGraph: grafos de estado, ciclos e fluxos condicionais |
| 05 | `05-multi-agente/` | Sistemas multi-agente com supervisor e comunicacao entre agentes |
| 06 | `06-observabilidade/` | Observabilidade com LangSmith e LangFuse |
| 07 | `07-projetos/` | Projetos integradores: chatbot de documentacao e assistente de pesquisa |

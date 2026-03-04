# Chatbot RAG com Memoria

Chatbot interativo que responde perguntas sobre seus documentos usando RAG (Retrieval Augmented Generation) com memoria de conversa.

## Arquitetura

- **RAG**: ChromaDB + OllamaEmbeddings para busca semantica
- **LLM**: qwen3:8b via Ollama
- **Memoria**: LangGraph com MemorySaver para historico de conversa
- **Pipeline**: retrieve -> generate (LangGraph StateGraph)

## Como usar

1. Coloque seus documentos `.txt` na pasta `docs/`

2. Execute a ingestao:
```bash
uv run python 07-projetos/chatbot-docs/ingest.py
```

3. Inicie o chatbot:
```bash
uv run python 07-projetos/chatbot-docs/main.py
```

4. Faca perguntas sobre seus documentos!

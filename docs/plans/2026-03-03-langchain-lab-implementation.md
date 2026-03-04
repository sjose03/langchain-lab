# LangChain Lab Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create a progressive study repository for learning LangChain and LangGraph using Ollama locally.

**Architecture:** Modular structure with 7 numbered modules (01-fundamentos through 07-projetos). Each module contains Jupyter notebooks for interactive learning and Python scripts for complete projects. All examples use Ollama for LLM inference with no external API costs.

**Tech Stack:** Python 3.12+, uv, LangChain v1.x, LangGraph v1.x, langchain-ollama, ChromaDB, LangFuse, Jupyter

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `.python-version`
- Create: `README.md`
- Create: directory structure for all modules

**Step 1: Create `.python-version`**

```
3.12
```

**Step 2: Create `pyproject.toml`**

```toml
[project]
name = "langchain-lab"
version = "0.1.0"
description = "Repositorio de estudo progressivo de LangChain e LangGraph com Ollama"
requires-python = ">=3.12"
dependencies = [
    "langchain>=1.0.0",
    "langgraph>=1.0.0",
    "langchain-ollama>=0.3.0",
    "langchain-community>=0.3.0",
    "langgraph-supervisor>=0.0.1",
    "langgraph-checkpoint>=2.0.0",
    "chromadb>=0.5.0",
    "langchain-chroma>=0.2.0",
    "langfuse>=2.0.0",
    "jupyter>=1.0.0",
    "ipykernel>=6.0.0",
    "python-dotenv>=1.0.0",
    "beautifulsoup4>=4.12.0",
    "langchain-text-splitters>=0.3.0",
    "numpy>=1.26.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

**Step 3: Create `.env.example`**

```env
# Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text

# LangSmith (opcional - para modulo 06)
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=your-key-here

# LangFuse (opcional - para modulo 06)
# LANGFUSE_PUBLIC_KEY=your-key-here
# LANGFUSE_SECRET_KEY=your-key-here
# LANGFUSE_HOST=http://localhost:3000
```

**Step 4: Create `.gitignore`**

```
__pycache__/
*.pyc
.env
.venv/
*.egg-info/
.ipynb_checkpoints/
chroma_db/
*.db
.uv/
uv.lock
```

**Step 5: Create all module directories**

```bash
mkdir -p 01-fundamentos 02-rag/dados 03-agentes 04-langgraph 05-multi-agente/05-comparacao 06-observabilidade 07-projetos/chatbot-docs/docs 07-projetos/assistente-pesquisa
```

**Step 6: Create `README.md`**

A README in Portuguese explaining:
- What the repo is
- Prerequisites (Python 3.12+, Ollama, a model like qwen3:8b)
- How to set up (`uv sync`, copy .env, `ollama pull qwen3:8b`)
- Module overview (01 through 07 with one-line descriptions)
- How to run notebooks (`uv run jupyter notebook`)

**Step 7: Initialize uv and install dependencies**

```bash
uv sync
```

**Step 8: Register Jupyter kernel**

```bash
uv run python -m ipykernel install --user --name langchain-lab --display-name "LangChain Lab"
```

**Step 9: Commit**

```bash
git add pyproject.toml .env.example .gitignore .python-version README.md 01-fundamentos/ 02-rag/ 03-agentes/ 04-langgraph/ 05-multi-agente/ 06-observabilidade/ 07-projetos/
git commit -m "feat: scaffold project with uv, dependencies, and module structure"
```

---

### Task 2: Module 01 — Notebook 01-hello-llm

**Files:**
- Create: `01-fundamentos/01-hello-llm.ipynb`

**Content:** A Jupyter notebook with these cells:

**Cell 1 (markdown):** Title and explanation of what LangChain is, what Ollama is, what we'll do.

**Cell 2 (code):** Setup - load env vars

```python
from dotenv import load_dotenv
load_dotenv()
```

**Cell 3 (markdown):** Explain ChatOllama — the LangChain wrapper for Ollama chat models.

**Cell 4 (code):** First LLM call

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:8b", temperature=0)

response = llm.invoke("Explique o que eh inteligencia artificial em 2 frases.")
print(response.content)
```

**Cell 5 (markdown):** Explain the difference between `invoke`, `stream`, and `batch`.

**Cell 6 (code):** Streaming

```python
for chunk in llm.stream("Conte uma piada curta sobre programadores."):
    print(chunk.content, end="", flush=True)
```

**Cell 7 (code):** Batch

```python
responses = llm.batch([
    "Capital do Brasil?",
    "Capital da Franca?",
    "Capital do Japao?",
])
for r in responses:
    print(r.content)
```

**Cell 8 (markdown):** Explain messages (SystemMessage, HumanMessage, AIMessage).

**Cell 9 (code):** Using messages

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="Voce eh um assistente que responde sempre em rimas."),
    HumanMessage(content="O que eh Python?"),
]

response = llm.invoke(messages)
print(response.content)
```

**Cell 10 (markdown):** Summary and next steps.

**Step: Commit**

```bash
git add 01-fundamentos/01-hello-llm.ipynb
git commit -m "feat: add 01-hello-llm notebook - first Ollama call with ChatOllama"
```

---

### Task 3: Module 01 — Notebook 02-prompts

**Files:**
- Create: `01-fundamentos/02-prompts.ipynb`

**Content:**

**Key concepts to teach:**
- `PromptTemplate` for simple string templates with variables
- `ChatPromptTemplate` for chat-style prompts with roles
- Few-shot prompting with `FewShotChatMessagePromptTemplate`
- Partial variables and piping prompts to LLMs

**Core code examples:**

```python
from langchain_core.prompts import PromptTemplate

# Simple template
template = PromptTemplate.from_template(
    "Traduza o seguinte texto para {idioma}: {texto}"
)
prompt = template.invoke({"idioma": "ingles", "texto": "Bom dia, como vai?"})
print(prompt.text)
```

```python
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "Voce eh um especialista em {area}."),
    ("human", "{pergunta}"),
])

prompt = chat_template.invoke({"area": "culinaria", "pergunta": "Como fazer pao?"})
print(prompt.messages)
```

```python
# Few-shot example
from langchain_core.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate

examples = [
    {"input": "feliz", "output": "triste"},
    {"input": "alto", "output": "baixo"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "Voce diz o antonimo da palavra."),
    few_shot,
    ("human", "{input}"),
])

# Connect to LLM
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b", temperature=0)
chain = final_prompt | llm
response = chain.invoke({"input": "rapido"})
print(response.content)
```

**Commit:** `"feat: add 02-prompts notebook - templates, chat prompts, few-shot"`

---

### Task 4: Module 01 — Notebook 03-chains

**Files:**
- Create: `01-fundamentos/03-chains.ipynb`

**Content:**

**Key concepts to teach:**
- LCEL (LangChain Expression Language) — the `|` pipe operator
- `RunnableSequence` — what the pipe creates under the hood
- `RunnablePassthrough` — passing data through unchanged
- `RunnableLambda` — custom transformation functions
- `RunnableParallel` — running multiple chains in parallel

**Core code examples:**

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="qwen3:8b", temperature=0)

# Simple chain: prompt | llm | parser
prompt = ChatPromptTemplate.from_template("Resuma em uma frase: {texto}")
chain = prompt | llm | StrOutputParser()

result = chain.invoke({"texto": "Python eh uma linguagem de programacao..."})
print(result)
```

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

prompt_resumo = ChatPromptTemplate.from_template("Resuma: {texto}")
prompt_sentimento = ChatPromptTemplate.from_template("Qual o sentimento: {texto}")

# Parallel chains
analysis = RunnableParallel(
    resumo=prompt_resumo | llm | StrOutputParser(),
    sentimento=prompt_sentimento | llm | StrOutputParser(),
)
result = analysis.invoke({"texto": "Adorei o novo filme, foi incrivel!"})
print(result)  # {"resumo": "...", "sentimento": "..."}
```

```python
from langchain_core.runnables import RunnableLambda

# Custom transformation
def uppercase(text: str) -> str:
    return text.upper()

chain = prompt | llm | StrOutputParser() | RunnableLambda(uppercase)
```

**Commit:** `"feat: add 03-chains notebook - LCEL pipe operator and Runnables"`

---

### Task 5: Module 01 — Notebook 04-output-parsers

**Files:**
- Create: `01-fundamentos/04-output-parsers.ipynb`

**Key concepts:**
- `StrOutputParser` — plain text
- `JsonOutputParser` — structured JSON output
- `PydanticOutputParser` — validate with Pydantic models
- `CommaSeparatedListOutputParser` — lists
- Using `with_structured_output()` for Ollama models that support it

**Core code:**

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:8b", temperature=0)
parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_template(
    "Liste 3 linguagens de programacao com nome e ano de criacao.\n"
    "{format_instructions}"
)

chain = prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser
result = chain.invoke({})
print(result)  # [{"nome": "Python", "ano": 1991}, ...]
```

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Cidade(BaseModel):
    nome: str = Field(description="Nome da cidade")
    pais: str = Field(description="Pais da cidade")
    populacao: int = Field(description="Populacao aproximada")

parser = PydanticOutputParser(pydantic_object=Cidade)
# ... similar chain setup
```

**Commit:** `"feat: add 04-output-parsers notebook - JSON, Pydantic, list parsers"`

---

### Task 6: Module 01 — Notebook 05-memoria

**Files:**
- Create: `01-fundamentos/05-memoria.ipynb`

**Key concepts:**
- Why memory matters for chatbots
- Manual message history management
- `ChatMessageHistory` from langchain_core
- `RunnableWithMessageHistory` for automatic history injection
- Trimming strategies for long conversations

**Core code:**

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:8b", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Voce eh um assistente prestativo."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# First message
config = {"configurable": {"session_id": "user-1"}}
r1 = with_history.invoke({"input": "Meu nome eh Jose"}, config=config)
print(r1.content)

# Second message — remembers the name
r2 = with_history.invoke({"input": "Qual eh meu nome?"}, config=config)
print(r2.content)
```

**Commit:** `"feat: add 05-memoria notebook - chat history and RunnableWithMessageHistory"`

---

### Task 7: Module 02 — Notebook 01-embeddings

**Files:**
- Create: `02-rag/01-embeddings.ipynb`

**Key concepts:**
- What are embeddings (vectors that capture meaning)
- Generating embeddings with Ollama (`OllamaEmbeddings`)
- Cosine similarity between vectors
- Why embeddings matter for search

**Prerequisite note in notebook:** `ollama pull nomic-embed-text`

**Core code:**

```python
from langchain_ollama import OllamaEmbeddings
import numpy as np

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Single text
vector = embeddings.embed_query("Python eh uma linguagem de programacao")
print(f"Dimensoes: {len(vector)}")
print(f"Primeiros 5: {vector[:5]}")
```

```python
# Similarity comparison
texts = [
    "Python eh otimo para data science",
    "JavaScript roda no navegador",
    "Pandas facilita analise de dados com Python",
]
vectors = embeddings.embed_documents(texts)

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Python-data-science vs Pandas (similar) vs JavaScript (different)
print(f"Python vs Pandas: {cosine_similarity(vectors[0], vectors[2]):.3f}")
print(f"Python vs JavaScript: {cosine_similarity(vectors[0], vectors[1]):.3f}")
```

**Commit:** `"feat: add 01-embeddings notebook - OllamaEmbeddings and cosine similarity"`

---

### Task 8: Module 02 — Notebook 02-vector-store

**Files:**
- Create: `02-rag/02-vector-store.ipynb`

**Key concepts:**
- What is a vector store
- ChromaDB basics: create collection, add documents, query
- Using ChromaDB with LangChain's `Chroma` wrapper
- Similarity search with scores
- Persistence (saving to disk)

**Core code:**

```python
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Create in-memory vector store
db = Chroma(embedding_function=embeddings)

# Add documents
texts = [
    "Python foi criado por Guido van Rossum em 1991",
    "JavaScript foi criado por Brendan Eich em 1995",
    "Rust foi criado pela Mozilla em 2010",
    "Go foi criado pelo Google em 2009",
]
db.add_texts(texts)

# Similarity search
results = db.similarity_search("linguagem criada pela Mozilla", k=2)
for doc in results:
    print(doc.page_content)
```

```python
# With scores
results_with_scores = db.similarity_search_with_score("linguagem do Google", k=2)
for doc, score in results_with_scores:
    print(f"[{score:.3f}] {doc.page_content}")
```

```python
# With persistence
db_persistent = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)
```

**Commit:** `"feat: add 02-vector-store notebook - ChromaDB with LangChain"`

---

### Task 9: Module 02 — Notebook 03-rag-pipeline

**Files:**
- Create: `02-rag/03-rag-pipeline.ipynb`
- Create: `02-rag/dados/python-historia.txt` (~500 words about Python history in Portuguese)

**Key concepts:**
- Complete RAG pipeline: Load -> Split -> Embed -> Store -> Retrieve -> Generate
- Document loaders (`TextLoader`)
- Text splitting (`RecursiveCharacterTextSplitter`)
- Retriever from vector store
- Chain with context injection

**Core code:**

```python
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Load
loader = TextLoader("dados/python-historia.txt")
docs = loader.load()

# 2. Split
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. Embed + Store
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma.from_documents(chunks, embeddings)

# 4. Retrieve
retriever = db.as_retriever(search_kwargs={"k": 3})

# 5. Generate
llm = ChatOllama(model="qwen3:8b", temperature=0)
prompt = ChatPromptTemplate.from_template(
    "Responda baseado no contexto abaixo.\n\n"
    "Contexto: {context}\n\n"
    "Pergunta: {question}"
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

result = chain.invoke("Quem criou Python?")
print(result)
```

**Commit:** `"feat: add 03-rag-pipeline notebook - complete RAG with ChromaDB"`

---

### Task 10: Module 02 — Notebook 04-rag-avancado

**Files:**
- Create: `02-rag/04-rag-avancado.ipynb`

**Key concepts:**
- Different chunking strategies (by character, recursive, semantic)
- Metadata filtering
- Multi-query retriever (LLM generates multiple search queries)
- Contextual compression (LLM filters relevant parts from retrieved docs)

**Core code examples:**

```python
# Different splitters comparison
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)

text = "..." # long text

recursive = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
character = CharacterTextSplitter(chunk_size=200, chunk_overlap=20, separator="\n")

print(f"Recursive: {len(recursive.split_text(text))} chunks")
print(f"Character: {len(character.split_text(text))} chunks")
```

```python
# Multi-query retriever
from langchain.retrievers.multi_query import MultiQueryRetriever

retriever_multi = MultiQueryRetriever.from_llm(
    retriever=db.as_retriever(),
    llm=llm,
)
docs = retriever_multi.invoke("Como Python lida com memoria?")
```

**Commit:** `"feat: add 04-rag-avancado notebook - chunking strategies and multi-query"`

---

### Task 11: Module 03 — Notebook 01-tools-basico

**Files:**
- Create: `03-agentes/01-tools-basico.ipynb`

**Key concepts:**
- What are tools (functions the LLM can call)
- `@tool` decorator
- Tool with type hints and docstrings
- `BaseTool` class for more complex tools
- Binding tools to LLM with `llm.bind_tools()`

**Note:** For the calculator tool, use `ast.literal_eval` or a safe math parser instead of `eval()` for security. The notebook should explain why raw `eval()` is dangerous.

**Core code:**

```python
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import ast
import operator

SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

def safe_calc(expr: str) -> float:
    """Safely evaluate a simple math expression."""
    tree = ast.parse(expr, mode='eval')
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        elif isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            return SAFE_OPS[type(node.op)](left, right)
        raise ValueError(f"Operacao nao suportada: {type(node)}")
    return _eval(tree)

@tool
def calcular(expressao: str) -> str:
    """Calcula uma expressao matematica simples. Exemplo: '2 + 3 * 4'"""
    try:
        return str(safe_calc(expressao))
    except Exception as e:
        return f"Erro: {e}"

@tool
def buscar_clima(cidade: str) -> str:
    """Busca o clima atual de uma cidade."""
    # Simulado para exemplo
    climas = {"Sao Paulo": "25C, nublado", "Rio": "32C, ensolarado"}
    return climas.get(cidade, "Cidade nao encontrada")

# Bind tools to LLM
llm = ChatOllama(model="qwen3:8b", temperature=0)
llm_with_tools = llm.bind_tools([calcular, buscar_clima])

# LLM decides which tool to call
response = llm_with_tools.invoke("Quanto eh 15 * 7 + 3?")
print(response.tool_calls)
```

**Commit:** `"feat: add 01-tools-basico notebook - defining and binding tools"`

---

### Task 12: Module 03 — Notebook 02-agente-react

**Files:**
- Create: `03-agentes/02-agente-react.ipynb`

**Key concepts:**
- ReAct pattern: Reasoning + Acting
- `create_react_agent` from `langgraph.prebuilt`
- Agent loop: think -> pick tool -> execute -> observe -> repeat
- Watching agent execution step by step

**Core code:**

```python
from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

@tool
def calcular(expressao: str) -> str:
    """Calcula uma expressao matematica simples."""
    # Uses safe_calc from previous notebook
    import ast, operator
    SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    tree = ast.parse(expressao, mode='eval')
    def _ev(node):
        if isinstance(node, ast.Expression): return _ev(node.body)
        elif isinstance(node, ast.Constant): return node.value
        elif isinstance(node, ast.BinOp): return SAFE_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        raise ValueError(f"Nao suportado: {type(node)}")
    return str(_ev(tree))

@tool
def buscar_capital(pais: str) -> str:
    """Retorna a capital de um pais."""
    capitais = {"Brasil": "Brasilia", "Franca": "Paris", "Japao": "Toquio"}
    return capitais.get(pais, "Desconhecido")

llm = ChatOllama(model="qwen3:8b", temperature=0)

agent = create_react_agent(llm, [calcular, buscar_capital])

# Run with step-by-step visibility
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Qual a capital do Brasil e quanto eh 42 * 17?"}]}
)

for msg in result["messages"]:
    print(f"{msg.__class__.__name__}: {msg.content}")
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"  Tool calls: {msg.tool_calls}")
```

**Commit:** `"feat: add 02-agente-react notebook - ReAct agent with create_react_agent"`

---

### Task 13: Module 03 — Notebook 03-agente-conversacional

**Files:**
- Create: `03-agentes/03-agente-conversacional.ipynb`

**Key concepts:**
- Agent with conversation memory
- Using checkpointer with `create_react_agent`
- `thread_id` for session management
- Multi-turn conversations where agent remembers context

**Core code:**

```python
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

@tool
def buscar_info(topico: str) -> str:
    """Busca informacoes sobre um topico."""
    info = {
        "python": "Python eh uma linguagem criada em 1991 por Guido van Rossum.",
        "langchain": "LangChain eh um framework para aplicacoes com LLMs.",
    }
    return info.get(topico.lower(), "Sem informacao sobre esse topico.")

llm = ChatOllama(model="qwen3:8b", temperature=0)
memory = MemorySaver()

agent = create_react_agent(llm, [buscar_info], checkpointer=memory)

config = {"configurable": {"thread_id": "conversa-1"}}

# Turn 1
r1 = agent.invoke(
    {"messages": [{"role": "user", "content": "Me fale sobre Python"}]},
    config=config,
)
print(r1["messages"][-1].content)

# Turn 2 — remembers context
r2 = agent.invoke(
    {"messages": [{"role": "user", "content": "Quem criou essa linguagem que voce mencionou?"}]},
    config=config,
)
print(r2["messages"][-1].content)
```

**Commit:** `"feat: add 03-agente-conversacional notebook - agent with memory"`

---

### Task 14: Module 04 — Notebook 01-primeiro-grafo

**Files:**
- Create: `04-langgraph/01-primeiro-grafo.ipynb`

**Key concepts:**
- What is LangGraph (state machines as graphs)
- `StateGraph` — the core class
- Nodes (functions that transform state)
- Edges (connections between nodes)
- `START` and `END` special nodes
- Compiling and running a graph
- Visualizing with `get_graph().draw_mermaid_png()`

**Core code:**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# 1. Define the state
class State(TypedDict):
    mensagem: str
    resultado: str

# 2. Define nodes (functions)
def processar(state: State) -> dict:
    return {"resultado": f"Processado: {state['mensagem'].upper()}"}

def finalizar(state: State) -> dict:
    return {"resultado": f"{state['resultado']} [DONE]"}

# 3. Build the graph
graph = StateGraph(State)
graph.add_node("processar", processar)
graph.add_node("finalizar", finalizar)

# 4. Add edges
graph.add_edge(START, "processar")
graph.add_edge("processar", "finalizar")
graph.add_edge("finalizar", END)

# 5. Compile
app = graph.compile()

# 6. Run
result = app.invoke({"mensagem": "ola mundo"})
print(result)
# {"mensagem": "ola mundo", "resultado": "Processado: OLA MUNDO [DONE]"}
```

```python
# Visualize the graph
from IPython.display import Image
Image(app.get_graph().draw_mermaid_png())
```

**Commit:** `"feat: add 01-primeiro-grafo notebook - StateGraph basics"`

---

### Task 15: Module 04 — Notebook 02-estado

**Files:**
- Create: `04-langgraph/02-estado.ipynb`

**Key concepts:**
- `TypedDict` for typed state
- How nodes return partial state updates (only changed keys)
- `Annotated` with reducer functions for accumulating state
- Using `operator.add` as reducer for message lists

**Core code:**

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
import operator

# State with a list that accumulates via add
class State(TypedDict):
    messages: Annotated[list[str], operator.add]
    count: int

def step_a(state: State) -> dict:
    return {
        "messages": ["Step A executado"],
        "count": state.get("count", 0) + 1,
    }

def step_b(state: State) -> dict:
    return {
        "messages": ["Step B executado"],
        "count": state["count"] + 1,
    }

graph = StateGraph(State)
graph.add_node("step_a", step_a)
graph.add_node("step_b", step_b)
graph.add_edge(START, "step_a")
graph.add_edge("step_a", "step_b")
graph.add_edge("step_b", END)

app = graph.compile()
result = app.invoke({"messages": [], "count": 0})
print(result)
# messages: ["Step A executado", "Step B executado"], count: 2
```

**Commit:** `"feat: add 02-estado notebook - typed state and reducers"`

---

### Task 16: Module 04 — Notebook 03-condicional

**Files:**
- Create: `04-langgraph/03-condicional.ipynb`

**Key concepts:**
- `add_conditional_edges` — routing based on state
- Router function that returns node name
- Multiple branches from a single node
- Real example: classify input -> route to appropriate handler

**Core code:**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langchain_ollama import ChatOllama

class State(TypedDict):
    pergunta: str
    categoria: str
    resposta: str

llm = ChatOllama(model="qwen3:8b", temperature=0)

def classificar(state: State) -> dict:
    response = llm.invoke(
        f"Classifique a pergunta em 'tecnica' ou 'geral'. "
        f"Responda APENAS com a categoria.\n"
        f"Pergunta: {state['pergunta']}"
    )
    return {"categoria": response.content.strip().lower()}

def responder_tecnica(state: State) -> dict:
    r = llm.invoke(f"Responda tecnicamente: {state['pergunta']}")
    return {"resposta": r.content}

def responder_geral(state: State) -> dict:
    r = llm.invoke(f"Responda de forma simples: {state['pergunta']}")
    return {"resposta": r.content}

def router(state: State) -> Literal["responder_tecnica", "responder_geral"]:
    if "tecnica" in state["categoria"]:
        return "responder_tecnica"
    return "responder_geral"

graph = StateGraph(State)
graph.add_node("classificar", classificar)
graph.add_node("responder_tecnica", responder_tecnica)
graph.add_node("responder_geral", responder_geral)

graph.add_edge(START, "classificar")
graph.add_conditional_edges("classificar", router)
graph.add_edge("responder_tecnica", END)
graph.add_edge("responder_geral", END)

app = graph.compile()
```

**Commit:** `"feat: add 03-condicional notebook - conditional edges and routing"`

---

### Task 17: Module 04 — Notebook 04-ciclos

**Files:**
- Create: `04-langgraph/04-ciclos.ipynb`

**Key concepts:**
- Cycles in graphs (node can loop back)
- Loop with a stopping condition
- Real example: iterative refinement (LLM improves its own answer)
- Max iterations to prevent infinite loops

**Core code (sketch — fill with LLM calls in implementation):**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langchain_ollama import ChatOllama

class State(TypedDict):
    task: str
    draft: str
    feedback: str
    iteration: int

llm = ChatOllama(model="qwen3:8b", temperature=0.7)

def write(state: State) -> dict:
    if state.get("feedback"):
        prompt = f"Reescreva melhorando com base no feedback.\nTexto: {state['draft']}\nFeedback: {state['feedback']}"
    else:
        prompt = f"Escreva um paragrafo sobre: {state['task']}"
    response = llm.invoke(prompt)
    return {"draft": response.content, "iteration": state.get("iteration", 0) + 1}

def review(state: State) -> dict:
    prompt = f"Avalie o texto. Se bom, diga 'APROVADO'. Senao, de feedback.\nTexto: {state['draft']}"
    response = llm.invoke(prompt)
    return {"feedback": response.content}

def should_continue(state: State) -> Literal["write", "__end__"]:
    if state["iteration"] >= 3:
        return "__end__"
    if "aprovado" in state["feedback"].lower():
        return "__end__"
    return "write"

graph = StateGraph(State)
graph.add_node("write", write)
graph.add_node("review", review)
graph.add_edge(START, "write")
graph.add_edge("write", "review")
graph.add_conditional_edges("review", should_continue)
app = graph.compile()
```

**Commit:** `"feat: add 04-ciclos notebook - cycles and iterative refinement"`

---

### Task 18: Module 04 — Notebook 05-human-in-the-loop

**Files:**
- Create: `04-langgraph/05-human-in-the-loop.ipynb`

**Key concepts:**
- `interrupt()` function to pause graph execution
- Resuming with `Command(resume=...)`
- Use case: approval workflow where human reviews before proceeding
- Checkpointer required for interrupt/resume

**Core code:**

```python
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

class State(TypedDict):
    proposta: str
    aprovado: bool
    resultado: str

def gerar_proposta(state: State) -> dict:
    return {"proposta": "Proposta: migrar banco de dados para PostgreSQL"}

def revisar_humano(state: State) -> dict:
    decision = interrupt({"proposta": state["proposta"], "acao": "Aprovar ou rejeitar?"})
    return {"aprovado": decision == "aprovar"}

def executar(state: State) -> dict:
    if state["aprovado"]:
        return {"resultado": "Migracao iniciada!"}
    return {"resultado": "Proposta rejeitada."}

graph = StateGraph(State)
graph.add_node("gerar", gerar_proposta)
graph.add_node("revisar", revisar_humano)
graph.add_node("executar", executar)
graph.add_edge(START, "gerar")
graph.add_edge("gerar", "revisar")
graph.add_edge("revisar", "executar")
graph.add_edge("executar", END)

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "review-1"}}

# Run until interrupt
result = app.invoke({"proposta": "", "aprovado": False, "resultado": ""}, config=config)
# Graph pauses at revisar_humano

# Resume with human decision
result = app.invoke(Command(resume="aprovar"), config=config)
print(result["resultado"])
```

**Commit:** `"feat: add 05-human-in-the-loop notebook - interrupt and resume"`

---

### Task 19: Module 04 — Notebook 06-memoria-e-persistencia

**Files:**
- Create: `04-langgraph/06-memoria-e-persistencia.ipynb`

**Key concepts:**
- `MemorySaver` — in-memory checkpointer
- Thread-based state persistence
- Retrieving state history with `get_state_history()`
- Shared memory between graphs via `InMemoryStore`

**Core code:**

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:8b", temperature=0)
checkpointer = MemorySaver()

agent = create_react_agent(llm, tools=[], checkpointer=checkpointer)

config = {"configurable": {"thread_id": "thread-1"}}

# Multiple turns with persistent state
agent.invoke({"messages": [{"role": "user", "content": "Meu nome eh Jose"}]}, config=config)
agent.invoke({"messages": [{"role": "user", "content": "Qual meu nome?"}]}, config=config)

# Access state history
for state in agent.get_state_history(config):
    print(f"Step: {len(state.values.get('messages', []))} messages")
```

```python
# Shared memory with InMemoryStore
store = InMemoryStore()

agent1 = create_react_agent(llm, tools=[], checkpointer=checkpointer, store=store)
agent2 = create_react_agent(llm, tools=[], checkpointer=checkpointer, store=store)
# Both agents can read/write to the same store
```

**Commit:** `"feat: add 06-memoria-e-persistencia notebook - checkpointing and Store"`

---

### Task 20: Module 04 — Notebook 07-subgrafos

**Files:**
- Create: `04-langgraph/07-subgrafos.ipynb`

**Key concepts:**
- Composing graphs inside graphs
- Subgraph as a node in parent graph
- State mapping between parent and child graphs
- Modularizing complex workflows

**Core code:**

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# Child graph (subgraph)
class ChildState(TypedDict):
    text: str
    processed: str

def clean(state: ChildState) -> dict:
    return {"processed": state["text"].strip().lower()}

child = StateGraph(ChildState)
child.add_node("clean", clean)
child.add_edge(START, "clean")
child.add_edge("clean", END)
child_graph = child.compile()

# Parent graph
class ParentState(TypedDict):
    input: str
    output: str

def prepare(state: ParentState) -> dict:
    result = child_graph.invoke({"text": state["input"]})
    return {"output": result["processed"]}

parent = StateGraph(ParentState)
parent.add_node("prepare", prepare)
parent.add_edge(START, "prepare")
parent.add_edge("prepare", END)
app = parent.compile()
```

**Commit:** `"feat: add 07-subgrafos notebook - composing graphs inside graphs"`

---

### Task 21: Module 05 — Notebook 01-supervisor

**Files:**
- Create: `05-multi-agente/01-supervisor.ipynb`

**Key concepts:**
- Supervisor pattern: one agent routes to specialists
- `create_supervisor` from `langgraph_supervisor`
- `create_react_agent` for specialist agents
- Supervisor decides which agent handles each task

**Core code:**

```python
from langchain_ollama import ChatOllama
from langgraph_supervisor import create_supervisor
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

@tool
def pesquisar(query: str) -> str:
    """Pesquisa informacoes sobre um topico."""
    dados = {
        "python": "Python eh usada por 12 milhoes de devs no mundo.",
        "ia": "O mercado de IA deve atingir 300 bilhoes de dolares em 2026.",
    }
    return dados.get(query.lower(), "Sem dados sobre esse topico.")

@tool
def resumir(texto: str) -> str:
    """Resume um texto longo em uma frase."""
    llm = ChatOllama(model="qwen3:8b", temperature=0)
    r = llm.invoke(f"Resuma em uma frase: {texto}")
    return r.content

llm = ChatOllama(model="qwen3:8b", temperature=0)

pesquisador = create_react_agent(
    llm, tools=[pesquisar], name="pesquisador",
    prompt="Voce pesquisa informacoes sobre topicos.",
)

redator = create_react_agent(
    llm, tools=[resumir], name="redator",
    prompt="Voce resume e redige textos claros.",
)

supervisor = create_supervisor(
    [pesquisador, redator],
    model=llm,
    prompt="Voce coordena agentes. Delegue pesquisa ao pesquisador e redacao ao redator.",
)

app = supervisor.compile()

result = app.invoke({
    "messages": [{"role": "user", "content": "Pesquise sobre Python e resuma os dados."}]
})
```

**Commit:** `"feat: add 01-supervisor notebook - supervisor multi-agent pattern"`

---

### Task 22: Module 05 — Notebook 02-hierarquico

**Files:**
- Create: `05-multi-agente/02-hierarquico.ipynb`

**Key concepts:**
- Hierarchical pattern: supervisors of supervisors
- Top-level supervisor delegates to team supervisors
- Team supervisors delegate to specialist agents
- Use case: research team + writing team coordinated by a top-level supervisor

**Implementation:** Build on Task 21 patterns but with nested `create_supervisor` calls. Create a research team supervisor and a writing team supervisor, coordinated by a top-level supervisor.

**Commit:** `"feat: add 02-hierarquico notebook - hierarchical multi-agent pattern"`

---

### Task 23: Module 05 — Notebook 03-colaborativo

**Files:**
- Create: `05-multi-agente/03-colaborativo.ipynb`

**Key concepts:**
- Collaborative pattern: agents as peers with shared state
- No supervisor — agents hand off to each other via edges
- Shared state via LangGraph `StateGraph`
- Use case: researcher -> writer -> reviewer pipeline

**Implementation:** Build a StateGraph where each node is an agent-like function that processes shared state and passes it to the next.

**Commit:** `"feat: add 03-colaborativo notebook - collaborative peer agents"`

---

### Task 24: Module 05 — Notebook 04-plan-and-execute

**Files:**
- Create: `05-multi-agente/04-plan-and-execute.ipynb`

**Key concepts:**
- Plan-and-Execute pattern: one agent creates a plan, others execute steps
- Planner breaks task into sub-tasks
- Executor agents handle each sub-task
- Replanner adjusts plan based on results

**Implementation:** LangGraph workflow with planner node -> executor loop -> replanner conditional edge.

**Commit:** `"feat: add 04-plan-and-execute notebook - plan-and-execute pattern"`

---

### Task 25: Module 05 — Script 05-comparacao

**Files:**
- Create: `05-multi-agente/05-comparacao/comparar.py`
- Create: `05-multi-agente/05-comparacao/README.md`

**Key concepts:**
- Run the same task through supervisor, collaborative, and plan-and-execute patterns
- Compare results, number of steps, messages exchanged
- Print comparison table

**Commit:** `"feat: add 05-comparacao script - comparing multi-agent architectures"`

---

### Task 26: Module 06 — Notebook 01-langsmith-intro

**Files:**
- Create: `06-observabilidade/01-langsmith-intro.ipynb`

**Key concepts:**
- What is LangSmith (tracing, evaluation, monitoring)
- Setting up with environment variables
- Viewing traces in the LangSmith UI
- Trace anatomy: runs, spans, inputs, outputs, latency, token usage
- Note: requires free LangSmith account at smith.langchain.com

**Core code:**

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-key"  # from smith.langchain.com

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOllama(model="qwen3:8b", temperature=0)
prompt = ChatPromptTemplate.from_template("Explique {conceito} para uma crianca.")
chain = prompt | llm

# This invocation will be traced in LangSmith
result = chain.invoke({"conceito": "gravidade"})
print(result.content)
# Check traces at https://smith.langchain.com
```

**Commit:** `"feat: add 01-langsmith-intro notebook - tracing with LangSmith"`

---

### Task 27: Module 06 — Notebook 02-langfuse

**Files:**
- Create: `06-observabilidade/02-langfuse.ipynb`

**Key concepts:**
- LangFuse as open-source alternative to LangSmith
- Running LangFuse locally with Docker
- LangFuse callback handler for LangChain
- Viewing traces, costs, latency

**Core code:**

```python
from langfuse.callback import CallbackHandler

langfuse_handler = CallbackHandler(
    public_key="pk-...",
    secret_key="sk-...",
    host="http://localhost:3000",  # local LangFuse
)

from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b", temperature=0)

# Pass callback to chain
result = llm.invoke("Ola!", config={"callbacks": [langfuse_handler]})
```

**Commit:** `"feat: add 02-langfuse notebook - open-source observability with LangFuse"`

---

### Task 28: Module 06 — Notebook 03-debugging-traces

**Files:**
- Create: `06-observabilidade/03-debugging-traces.ipynb`

**Key concepts:**
- Using verbose mode for debugging
- LangChain debug mode (`set_debug(True)`)
- Analyzing agent traces to find bottlenecks
- Common issues: too many tool calls, context too long, wrong tool selection

**Core code:**

```python
from langchain.globals import set_debug, set_verbose

set_debug(True)
set_verbose(True)

# Run a complex agent and observe the full trace
from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

@tool
def buscar(query: str) -> str:
    """Busca informacoes."""
    return f"Resultado para: {query}"

llm = ChatOllama(model="qwen3:8b", temperature=0)
agent = create_react_agent(llm, [buscar])

result = agent.invoke({"messages": [{"role": "user", "content": "Pesquise sobre Python"}]})
# Observe detailed output in notebook

set_debug(False)
set_verbose(False)
```

**Commit:** `"feat: add 03-debugging-traces notebook - debugging with verbose and debug modes"`

---

### Task 29: Module 07 — Project chatbot-docs

**Files:**
- Create: `07-projetos/chatbot-docs/main.py`
- Create: `07-projetos/chatbot-docs/ingest.py`
- Create: `07-projetos/chatbot-docs/README.md`
- Create: `07-projetos/chatbot-docs/docs/exemplo.txt` (sample doc)

**Description:** A complete chatbot that:
1. `ingest.py` — loads documents from `docs/`, splits, embeds, stores in ChromaDB
2. `main.py` — interactive CLI chatbot with RAG + conversation memory using LangGraph
3. Uses LangGraph StateGraph for the conversation flow with MemorySaver checkpointing

**Key architecture of `main.py`:**
- StateGraph with nodes: `retrieve` -> `generate` -> `respond`
- MemorySaver for conversation continuity
- Interactive loop: `while True: user_input = input("> ")`
- Retriever from persisted ChromaDB

**Commit:** `"feat: add chatbot-docs project - RAG chatbot with memory"`

---

### Task 30: Module 07 — Project assistente-pesquisa

**Files:**
- Create: `07-projetos/assistente-pesquisa/main.py`
- Create: `07-projetos/assistente-pesquisa/README.md`

**Description:** A LangGraph multi-agent research assistant that:
1. Receives a research topic
2. Planner agent breaks it into sub-questions
3. Researcher agent answers each sub-question (using simulated tools)
4. Writer agent compiles findings into a structured report
5. Reviewer agent provides feedback
6. Iterative refinement loop (max 2 iterations)

**Architecture:** Uses `create_supervisor` from `langgraph_supervisor` to coordinate planner, researcher, writer, and reviewer agents built with `create_react_agent`.

**Commit:** `"feat: add assistente-pesquisa project - multi-agent research assistant"`

---

### Task 31: Final Review and Cleanup

**Steps:**

1. Verify all notebooks and scripts exist
2. Ensure `.env.example` has all needed variables
3. Update `README.md` with final module descriptions and setup instructions
4. Run `uv sync` to ensure dependencies install cleanly
5. Final commit

```bash
git add -A
git commit -m "docs: final review and README update"
```

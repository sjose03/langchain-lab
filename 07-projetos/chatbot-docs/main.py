"""
Chatbot RAG com Memoria usando LangGraph.

Uso: uv run python 07-projetos/chatbot-docs/main.py

Prerequisito: execute ingest.py primeiro para indexar os documentos.
"""
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
import operator
import os
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

# Setup
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
    collection_name="chatbot-docs",
)
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatOllama(model="qwen3:8b", temperature=0)

# State
class ChatState(TypedDict):
    question: str
    context: str
    answer: str
    history: Annotated[list[dict], operator.add]

# Nodes
def retrieve(state: ChatState) -> dict:
    docs = retriever.invoke(state["question"])
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"context": context}

def generate(state: ChatState) -> dict:
    history_text = ""
    for entry in state.get("history", [])[-6:]:  # Ultimas 3 trocas
        history_text += f"Usuario: {entry.get('question', '')}\nAssistente: {entry.get('answer', '')}\n"

    prompt = ChatPromptTemplate.from_template(
        "Voce eh um assistente que responde perguntas baseado nos documentos fornecidos.\n"
        "Se a resposta nao estiver no contexto, diga que nao sabe.\n\n"
        "Historico da conversa:\n{history}\n\n"
        "Contexto dos documentos:\n{context}\n\n"
        "Pergunta: {question}"
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "history": history_text,
        "context": state["context"],
        "question": state["question"],
    })

    return {
        "answer": answer,
        "history": [{"question": state["question"], "answer": answer}],
    }

# Graph
graph = StateGraph(ChatState)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

def main():
    print("=" * 50)
    print("  Chatbot RAG com Memoria")
    print("  Digite 'sair' para encerrar")
    print("=" * 50)

    config = {"configurable": {"thread_id": "session-1"}}

    while True:
        question = input("\nVoce: ").strip()
        if not question:
            continue
        if question.lower() in ("sair", "exit", "quit"):
            print("Ate logo!")
            break

        result = app.invoke(
            {"question": question, "context": "", "answer": "", "history": []},
            config=config,
        )
        print(f"\nBot: {result['answer']}")

if __name__ == "__main__":
    main()

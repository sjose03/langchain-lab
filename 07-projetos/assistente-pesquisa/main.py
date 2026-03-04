"""
Assistente de Pesquisa Multi-Agente.

Recebe um topico, pesquisa informacoes, e gera um relatorio estruturado.
Usa LangGraph com padrao supervisor para coordenar agentes.

Uso: uv run python 07-projetos/assistente-pesquisa/main.py
"""
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
import operator
from dotenv import load_dotenv

load_dotenv()

llm = ChatOllama(model="qwen3:8b", temperature=0)

# State
class ResearchState(TypedDict):
    topic: str
    sub_questions: list[str]
    findings: Annotated[list[str], operator.add]
    current_question_idx: int
    report_draft: str
    review_feedback: str
    final_report: str
    iteration: int

# --- Agente Planejador ---
def planner(state: ResearchState) -> dict:
    """Decompoe o topico em sub-perguntas de pesquisa."""
    print("\n>> Planejador: criando sub-perguntas...")
    r = llm.invoke(
        f"Dado o topico de pesquisa: '{state['topic']}'\n"
        f"Crie EXATAMENTE 3 sub-perguntas de pesquisa, uma por linha.\n"
        f"Formato: 1. pergunta\n2. pergunta\n3. pergunta"
    )
    questions = [
        line.strip().lstrip("0123456789.").strip()
        for line in r.content.strip().split("\n")
        if line.strip() and any(c.isalpha() for c in line)
    ][:3]
    for i, q in enumerate(questions):
        print(f"   {i+1}. {q}")
    return {"sub_questions": questions, "current_question_idx": 0}

# --- Agente Pesquisador ---
def researcher(state: ResearchState) -> dict:
    """Pesquisa e responde a sub-pergunta atual."""
    idx = state["current_question_idx"]
    if idx >= len(state["sub_questions"]):
        return {"findings": []}

    question = state["sub_questions"][idx]
    print(f"\n>> Pesquisador: investigando '{question[:60]}...'")

    r = llm.invoke(
        f"Pesquise e responda de forma detalhada (3-4 frases):\n{question}"
    )
    finding = f"**{question}**\n{r.content}"
    return {
        "findings": [finding],
        "current_question_idx": idx + 1,
    }

def should_research_more(state: ResearchState) -> Literal["researcher", "writer"]:
    if state["current_question_idx"] < len(state["sub_questions"]):
        return "researcher"
    return "writer"

# --- Agente Redator ---
def writer(state: ResearchState) -> dict:
    """Compila as descobertas em um relatorio estruturado."""
    print("\n>> Redator: compilando relatorio...")
    all_findings = "\n\n".join(state["findings"])
    r = llm.invoke(
        f"Compile as seguintes descobertas em um relatorio estruturado "
        f"sobre '{state['topic']}'.\n"
        f"Use secoes com titulos em markdown. Seja conciso mas completo.\n\n"
        f"Descobertas:\n{all_findings}"
    )
    return {"report_draft": r.content, "iteration": state.get("iteration", 0) + 1}

# --- Agente Revisor ---
def reviewer(state: ResearchState) -> dict:
    """Revisa o relatorio e da feedback."""
    print("\n>> Revisor: avaliando relatorio...")
    r = llm.invoke(
        f"Revise o relatorio abaixo. Se estiver bom, responda APENAS 'APROVADO'.\n"
        f"Senao, de feedback breve sobre o que melhorar.\n\n"
        f"{state['report_draft']}"
    )
    feedback = r.content.strip()
    print(f"   Feedback: {feedback[:100]}...")
    return {"review_feedback": feedback}

def should_revise(state: ResearchState) -> Literal["writer", "finalize"]:
    if state["iteration"] >= 2:
        return "finalize"
    if "aprovado" in state["review_feedback"].lower():
        return "finalize"
    return "writer"

# --- Finalizador ---
def finalize(state: ResearchState) -> dict:
    """Produz a versao final do relatorio."""
    print("\n>> Finalizando relatorio...")
    return {"final_report": state["report_draft"]}

# --- Montar o Grafo ---
graph = StateGraph(ResearchState)

graph.add_node("planner", planner)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)
graph.add_node("finalize", finalize)

graph.add_edge(START, "planner")
graph.add_edge("planner", "researcher")
graph.add_conditional_edges("researcher", should_research_more)
graph.add_edge("writer", "reviewer")
graph.add_conditional_edges("reviewer", should_revise)
graph.add_edge("finalize", END)

app = graph.compile()

def main():
    print("=" * 50)
    print("  Assistente de Pesquisa Multi-Agente")
    print("=" * 50)

    topic = input("\nDigite o topico de pesquisa: ").strip()
    if not topic:
        topic = "O impacto da inteligencia artificial no mercado de trabalho"
        print(f"Usando topico padrao: {topic}")

    print(f"\nPesquisando sobre: {topic}\n")

    result = app.invoke({
        "topic": topic,
        "sub_questions": [],
        "findings": [],
        "current_question_idx": 0,
        "report_draft": "",
        "review_feedback": "",
        "final_report": "",
        "iteration": 0,
    })

    print("\n" + "=" * 50)
    print("  RELATORIO FINAL")
    print("=" * 50)
    print(result["final_report"])

if __name__ == "__main__":
    main()

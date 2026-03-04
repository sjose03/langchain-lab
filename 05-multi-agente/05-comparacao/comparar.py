"""
Comparacao de Arquiteturas Multi-Agente

Executa a mesma tarefa com duas arquiteturas diferentes
e compara os resultados.

Uso: uv run python 05-multi-agente/05-comparacao/comparar.py
"""
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
import operator
import time

llm = ChatOllama(model="llama3.2", temperature=0)

TASK = "Explique os beneficios de usar testes automatizados em software"

# --- Arquitetura Colaborativa ---
class CollabState(TypedDict):
    topic: str
    research: str
    draft: str
    final: str

def collab_research(state: CollabState) -> dict:
    r = llm.invoke(f"Liste 3 fatos sobre: {state['topic']}")
    return {"research": r.content}

def collab_write(state: CollabState) -> dict:
    r = llm.invoke(f"Escreva um paragrafo sobre:\n{state['research']}")
    return {"draft": r.content}

def collab_review(state: CollabState) -> dict:
    r = llm.invoke(f"Melhore este texto:\n{state['draft']}")
    return {"final": r.content}

collab = StateGraph(CollabState)
collab.add_node("research", collab_research)
collab.add_node("write", collab_write)
collab.add_node("review", collab_review)
collab.add_edge(START, "research")
collab.add_edge("research", "write")
collab.add_edge("write", "review")
collab.add_edge("review", END)
collab_app = collab.compile()

# --- Arquitetura Plan-and-Execute ---
class PlanState(TypedDict):
    objective: str
    plan: list[str]
    current_step: int
    results: Annotated[list[str], operator.add]
    final_answer: str

def plan(state: PlanState) -> dict:
    r = llm.invoke(f"Crie 3 etapas para: {state['objective']}\nFormato: 1. 2. 3.")
    steps = [l.strip() for l in r.content.split("\n") if l.strip() and l.strip()[0].isdigit()][:3]
    return {"plan": steps, "current_step": 0}

def execute(state: PlanState) -> dict:
    idx = state["current_step"]
    if idx >= len(state["plan"]):
        return {"results": []}
    step = state["plan"][idx]
    r = llm.invoke(f"Execute: {step}")
    return {"results": [r.content[:200]], "current_step": idx + 1}

def should_continue(state: PlanState):
    return "synthesize" if state["current_step"] >= len(state["plan"]) else "execute"

def synthesize(state: PlanState) -> dict:
    r = llm.invoke(f"Compile:\n" + "\n".join(state["results"]))
    return {"final_answer": r.content}

pe = StateGraph(PlanState)
pe.add_node("plan", plan)
pe.add_node("execute", execute)
pe.add_node("synthesize", synthesize)
pe.add_edge(START, "plan")
pe.add_edge("plan", "execute")
pe.add_conditional_edges("execute", should_continue)
pe.add_edge("synthesize", END)
pe_app = pe.compile()

# --- Executar e Comparar ---
def run_and_measure(name, app, input_data):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    start = time.time()
    result = app.invoke(input_data)
    elapsed = time.time() - start
    return result, elapsed

print(f"Tarefa: {TASK}\n")

r1, t1 = run_and_measure(
    "Colaborativo",
    collab_app,
    {"topic": TASK, "research": "", "draft": "", "final": ""},
)

r2, t2 = run_and_measure(
    "Plan-and-Execute",
    pe_app,
    {"objective": TASK, "plan": [], "current_step": 0, "results": [], "final_answer": ""},
)

print(f"\n{'='*50}")
print(f"  COMPARACAO")
print(f"{'='*50}")
print(f"\nColaborativo:")
print(f"  Tempo: {t1:.1f}s")
print(f"  Resultado: {r1['final'][:200]}...")
print(f"\nPlan-and-Execute:")
print(f"  Tempo: {t2:.1f}s")
print(f"  Resultado: {r2['final_answer'][:200]}...")

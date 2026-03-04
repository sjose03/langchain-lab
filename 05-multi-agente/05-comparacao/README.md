# Comparacao de Arquiteturas Multi-Agente

Compara arquiteturas colaborativa e plan-and-execute na mesma tarefa.

## Como executar

```bash
cd /home/jose/projetos/langchain-lab
uv run python 05-multi-agente/05-comparacao/comparar.py
```

## O que compara

- **Colaborativo**: pipeline linear researcher -> writer -> reviewer
- **Plan-and-Execute**: planner cria etapas, executor executa cada uma

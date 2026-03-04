# Assistente de Pesquisa Multi-Agente

Sistema multi-agente que pesquisa um topico e gera um relatorio estruturado.

## Arquitetura

```
START -> Planejador -> Pesquisador (loop) -> Redator -> Revisor -> [Redator (revisao) | Finalizar] -> END
```

- **Planejador**: Decompoe o topico em 3 sub-perguntas
- **Pesquisador**: Investiga cada sub-pergunta (loop)
- **Redator**: Compila descobertas em relatorio markdown
- **Revisor**: Avalia qualidade e da feedback
- **Ciclo de revisao**: Max 2 iteracoes

## Como usar

```bash
uv run python 07-projetos/assistente-pesquisa/main.py
```

O sistema ira pedir um topico e gerar o relatorio automaticamente.

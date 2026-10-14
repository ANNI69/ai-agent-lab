# ai-agent-lab

A small **LangGraph agent with tools** plus an **LLM eval harness** for
prompt-regression testing. Built to be readable end-to-end: the whole RAG
path (chunking → embeddings → vector search) fits in one file, and the agent
graph is written explicitly with `StateGraph` instead of a prebuilt helper.

> Full walkthrough — what does what, when it runs, and why each choice was
> made — is in [REPORT.md](REPORT.md).

```
question ──▶ agent node (gpt-4.1-mini, grounded system prompt)
                 │ tool calls?
                 ├── yes ──▶ tools node ──┐
                 │   search_docs  (top-k vector search over docs/*.md)
                 │   read_document (guarded file read)
                 │   calculate     (whitelisted-AST arithmetic)
                 └── no ──── answer ◀──────┘ (loop back until final answer)
```

## Layout

| Path | What it is |
|---|---|
| `agentlab/rag.py` | chunking (300 chars / 50 overlap), `text-embedding-3-small`, in-memory vector search |
| `agentlab/tools.py` | the three tools, including AST-safe `calculate` and path-traversal-guarded `read_document` |
| `agentlab/agent.py` | explicit `StateGraph`: agent node ⇄ tool node with conditional edges |
| `agentlab/prompts.py` | grounded (iterated) prompt vs. naive baseline prompt |
| `evals/dataset.json` | 20-case golden set: 14 answerable, 6 unanswerable |
| `evals/run_eval.py` | runs both prompts, LLM-as-judge scoring, writes `evals/results/results.json` |
| `tests/` | key-free tests (fake embeddings + scripted model) |
| `.github/workflows/ci.yml` | GitHub Actions: `ruff` + `pytest` on every push/PR |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
export OPENAI_API_KEY=sk-...

python -m agentlab "Why is overlap used between chunks?"
python -m agentlab --prompt baseline "Why is overlap used between chunks?"
```

## Eval harness (the point of the repo)

```bash
python -m evals.run_eval            # 20 cases × 2 prompts
python -m evals.run_eval --limit 5  # smoke run
```

Each case runs under the **baseline** prompt and the **grounded** prompt; a
temperature-0 LLM judge verdicts every transcript on three axes:

- **grounded answer rate** — supported by retrieved evidence, or a correct refusal
- **answer accuracy** — correct on the 14 answerable questions
- **abstention accuracy** — refuses the 6 unanswerable questions

The delta between the two prompts is a *measured* number for how much
grounded prompting reduces hallucinations on a fixed golden set.

## Tests & CI

```bash
ruff check .
pytest
```

Tests need **no API key**: embeddings are a deterministic bag-of-words fake
and the model is a scripted fake, so tool execution, graph routing, chunking,
path guards, and eval math are all verified offline. CI runs both on every
push and pull request.

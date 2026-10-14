# Project Report — ai-agent-lab

**A LangGraph tool-using agent with an LLM eval harness, in Python.**
This report explains *what the project does*, *what is used where and when*, and
*why each choice was made* — written so it doubles as interview prep for the
resume entry it backs.

---

## 1. What this project is (resume claim → code)

The resume entry for **AgentLab** says:

| Resume claim | Where it lives in the code |
|---|---|
| "LangGraph agent as an explicit state graph (agent/tool nodes, conditional edges)" | `agentlab/agent.py` — `build_graph()` builds a `StateGraph` with an `agent` node, a `tools` node, and a conditional edge routed by `tools_condition` |
| "three typed tools: top-k vector search over a chunked corpus, a path-guarded document reader, and an AST-whitelisted calculator" | `agentlab/tools.py` — `search_docs`, `read_document`, `calculate`, all with type hints + docstrings |
| "Designed and iterated prompts to reduce hallucinations (grounded-only answering with explicit abstention)" | `agentlab/prompts.py` — `SYSTEM_PROMPT` (grounded) vs `BASELINE_PROMPT` (naive control) |
| "a purpose-built 20-case eval harness where an LLM judge scores grounded answer rate, answer accuracy, and abstention accuracy" | `evals/dataset.json` (14 answerable + 6 unanswerable cases) and `evals/run_eval.py` |
| "GitHub Actions CI (ruff + pytest) with API-key-free mocked tests" | `.github/workflows/ci.yml` and `tests/` (18 tests, zero network, zero keys) |

---

## 2. What it does (behavior you can see)

The agent answers questions about a small bundled knowledge base
(`docs/*.md` — six hand-written notes on RAG, chunking, vector search,
agents, prompt engineering, and LLM evaluation). It can:

1. **Answer from the knowledge base** — "What chunk size does the pipeline
   use?" → the agent calls `search_docs`, reads the retrieved chunks, answers
   *with the source filename*.
2. **Decide when it can't answer** — "What is the capital of France?" → the
   grounded prompt forbids outside knowledge, so the agent refuses with the
   exact abstention sentence. Refusing correctly is a *feature*, scored by the
   eval.
3. **Chain multiple tool calls** — a question needing both retrieval and math
   ("How many chunks would 10 pages of 300-character text produce?") makes the
   model loop: retrieve → calculate → answer.
4. **Measure itself** — the eval harness runs a fixed 20-question golden set
   twice (naive prompt vs grounded prompt) and scores every transcript with an
   LLM judge, producing three rates plus the delta between prompts.

Three ways to run it:

```bash
python -m agentlab "Why is overlap used between chunks?"   # one question
python -m agentlab                                          # interactive REPL
python -m evals.run_eval                                    # 20 cases × 2 prompts → evals/results/results.json
```

---

## 3. How it works — runtime flow of one question

```
$ python -m agentlab "How many dimensions does the embedding model produce?"
│
├─ 1. cli.py       parses args, picks the prompt variant (current|baseline)
├─ 2. prompts.py   SYSTEM_PROMPT is prepended as a system message
│                  (rule: answer ONLY from tool context; else abstain exactly;
│                   cite the source filename; never invent)
├─ 3. agent.py     build_graph() compiles the StateGraph:
│        START ──▶ agent ──[conditional edge: tools_condition]──┬──▶ tools ──▶ agent (loop)
│                                                                └──▶ END        │
│                  state = MessagesState (the full chat transcript travels with it)
│
├─ 4. agent node   ChatOpenAI(gpt-4.1-mini, temperature=0) sees the transcript.
│                  Case A: emits a final answer        → conditional edge routes to END
│                  Case B: emits tool_calls            → conditional edge routes to tools
├─ 5. tools node   ToolNode executes each requested tool in-process:
│        search_docs("dimensions embedding model")
│           └─ rag.py: query is embedded (text-embedding-3-small), compared with
│              cosine similarity against pre-chunked doc vectors, top-k=4 chunks
│              returned with their source filenames
│        read_document("vector-search.md")  → full file, path traversal blocked
│        calculate("1536 * 2")              → AST-whitelisted arithmetic only
│
├─ 6. loop         tool results are appended to state; the agent node runs again.
│                  Recursion limit 12 stops runaway loops.
│
└─ 7. cli.py       prints the final AI message; run() also returns the tool
                   evidence, which is exactly what the eval judge consumes later
```

Key point: **the graph is the product.** Everything else (RAG, prompts, eval)
exists to make this loop correct and measurable.

---

## 4. What is used, when, and why

### Core runtime

| Piece | Used when | Why |
|---|---|---|
| **LangGraph** (`StateGraph`, `MessagesState`) | always — it *is* the agent loop | The graph makes control flow explicit and inspectable: you can point at the node, the edge, and the state in an interview. Prebuilt helpers (`create_react_agent`) hide exactly that. State = full message list, so tool results travel with the transcript for free. |
| **`tools_condition`** | after every agent-node turn | One standard conditional edge decides "more tool calls, or final answer?" — the whole ReAct pattern in one line. |
| **`ToolNode`** | when the model emits `tool_calls` | Executes tools in-process, converts outputs to `ToolMessage`s, and feeds them back into state. |
| **ChatOpenAI `gpt-4.1-mini`, `temperature=0`** | every agent-node call | Small, cheap, fast model — appropriate for a routing + reading task. Temperature 0 makes behavior reproducible, which is a precondition for comparing prompts in the eval. |
| **`recursion_limit=12`** | every invoke | Hard stop on tool-loop runaway (a real failure mode: models re-calling tools endlessly). |

### The three tools (`agentlab/tools.py`)

| Tool | Used when | Why it exists / how it's safe |
|---|---|---|
| `search_docs(query)` | The model needs facts from the knowledge base | The RAG surface: top-k semantic search returning chunks **with source filenames** so answers can cite. |
| `read_document(filename)` | The model needs one whole document (e.g., to check something the chunks missed) | Direct read vs retrieval. **Safety:** the resolved path must stay inside `docs/` (path-traversal guard); unknown files return the list of available ones instead of failing silently. |
| `calculate(expression)` | A question needs arithmetic over retrieved numbers | LLMs are bad at arithmetic; giving them a calculator tool is the standard fix. **Safety:** the expression is parsed to an AST and every node whitelisted (`+ - * / // % **`, numbers) — no `eval`, no imports, no file access. |

### The retrieval layer (`agentlab/rag.py`)

| Choice | Used when | Why |
|---|---|---|
| **Markdown `docs/` as corpus** | indexing (first search call per process) | A self-contained, reviewable knowledge base makes the agent demoable offline-ish and the eval deterministic. |
| **Own chunker: 300 chars, 50 overlap, word-boundary snapping** | indexing | Small chunks keep embeddings topic-pure; overlap keeps facts that straddle a boundary retrievable from both sides; word snapping avoids cutting words (a classic chunker bug the unit tests pin down). |
| **`text-embedding-3-small`** | indexing + every query | 1536-dim, cheap, standard — and the *same model PDF-RAG uses*, so the skill transfers. |
| **`InMemoryVectorStore`** | every `search_docs` call | Zero infrastructure to demo a real RAG loop. Qdrant (used in the PDF-RAG project) is the production-grade cousin; an in-memory store is the honest choice for a 6-document lab. |

### The prompts (`agentlab/prompts.py`)

| Prompt | Used when | Why |
|---|---|---|
| `SYSTEM_PROMPT` ("grounded") | default for CLI and the eval's second arm | Five explicit rules: answer only from tool context, abstain with an exact sentence, cite the source file, never invent, stay short. Spelling out the refusal wording is what makes abstention reliable. |
| `BASELINE_PROMPT` ("helpful assistant") | eval's first arm only | The control. Without it, any eval number is unfalsifiable — you cannot claim grounding *helps* if you never measured the ungrounded version. |

### The eval harness (`evals/`)

| Choice | Used when | Why |
|---|---|---|
| **Golden set: 14 answerable + 6 unanswerable** | every eval run (fixed, never regenerated mid-experiment) | A fixed set makes runs comparable over time — this is regression testing for prompts, not exploration. Unanswerable cases exist specifically to catch hallucination. |
| **LLM-as-judge, temperature 0, JSON rubric** | scoring every transcript | Exact-string matching can't judge free-text answers. The judge sees the question, the retrieved evidence, the answer, and three yes/no questions → parseable verdict. |
| **Three metrics** | aggregation | *Grounded answer rate* (hallucination detector), *answer accuracy* (did answerable questions get right answers — prevents "always abstain" cheating), *abstention accuracy* (did unanswerable questions get refused). Read together, they catch each other's failure modes. |
| **Baseline-vs-grounded delta** | end of run | The single number that supports the resume's hallucination-reduction claim — measured, not asserted. |

Known judge caveats (documented in `docs/llm-evaluation.md` too): judges favor
verbose answers and share blind spots with the agent's model family — which is
why the rubric is decomposed into yes/no questions and a verdict sample should
be spot-checked by hand.

### Tests (`tests/`) — everything runs without an API key

| Fake/technique | Used when | Why |
|---|---|---|
| `BagOfWordsEmbeddings` | vector-search tests | Deterministic lexical vectors let us test *ranking and plumbing* offline. Semantic quality is exactly what the live eval measures — different concern, different tool. |
| `FakeMessagesListChatModel` | agent-graph tests | Script a tool-call turn and a final-answer turn to verify the full loop (conditional edge → ToolNode → back to agent) with zero network. |
| Path/temp-file tests | tool tests | The safety guarantees (traversal guard, AST whitelist) are the kind of thing that silently regresses — they get pinned explicitly. |

### CI (`.github/workflows/ci.yml`)

Runs on every push and PR: install deps → `ruff check .` → `pytest` on
Ubuntu/Python 3.12. No secrets involved, so CI works on forks and PRs —
the tests were *designed* to be key-free for exactly this reason.

---

## 5. Verified status

| Check | Result |
|---|---|
| `ruff check .` | clean |
| `pytest` | **18/18 passing** (tools, chunking, vector ranking, graph loop, eval math) |
| `python -m agentlab --help` | works without any API key |
| Git | initialized, committed, ready to push to `github.com/ANNI69/ai-agent-lab` |

**Pending (needs your `OPENAI_API_KEY`):**

1. `python -m evals.run_eval` — produces `evals/results/results.json` with the
   grounded-rate delta. Until this runs, the resume bullet intentionally quotes
   *no* number (there is a `% TODO` marker in the `.tex` for it).
2. `git remote add origin git@github.com:ANNI69/ai-agent-lab.git && git push -u origin main`
   — the resume links this repo; push before sending the resume out.

**Honest limitations** (know these before an interviewer asks):

- The vector store is in-memory and rebuilt per process — fine for a lab, not
  for a production service (that's what Qdrant/pgvector are for).
- Single-turn only: no checkpointer, so no multi-turn memory yet.
- The judge is the same model family as the agent; the rubric decomposition
  mitigates but does not eliminate shared blind spots.
- Test-time "embeddings" are lexical fakes; semantic retrieval quality is
  only claimed where it was actually measured (the eval harness).

---

## 6. File map

```
ai-agent-lab/
├── agentlab/
│   ├── agent.py       # LangGraph StateGraph: agent ⇄ tools, run() entry point
│   ├── tools.py       # search_docs, read_document (path-guarded), calculate (AST-safe)
│   ├── rag.py         # chunking, embeddings, in-memory vector search (top-k)
│   ├── prompts.py     # SYSTEM_PROMPT (grounded) vs BASELINE_PROMPT (control)
│   ├── cli.py         # `python -m agentlab` one-shot + REPL
│   └── __main__.py
├── docs/              # 6 markdown docs: the agent's knowledge base
├── evals/
│   ├── dataset.json   # 20-case golden set (14 answerable, 6 unanswerable)
│   └── run_eval.py    # baseline vs grounded × LLM judge → results.json
├── tests/             # 18 key-free tests (fake embeddings + scripted model)
├── .github/workflows/ci.yml   # ruff + pytest on every push/PR
├── requirements.txt / requirements-dev.txt / Makefile / README.md
└── REPORT.md          # this file
```

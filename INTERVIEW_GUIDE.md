# Interview Guide — `ai-agent-lab`

A walkthrough of **what this project is, why it exists, what it does, how it
does it (with the theory behind each choice), the technologies used, and the
flow of every process**. Written to be used as interview prep: each section
ends with the kind of thing you can say out loud.

---

## 1. What this project is

**One-sentence version:** A small, readable LangGraph agent that answers
questions from a bundled Markdown knowledge base using tools (semantic search,
guarded file read, safe calculator), plus a regression harness that measures
how much a grounded prompt reduces hallucinations compared to a naive prompt.

It is deliberately a **lab**, not a product:

- The entire RAG path — chunking → embedding → vector search — fits in one file
  (`agentlab/rag.py`).
- The agent loop is an **explicit `StateGraph`**, written by hand rather than
  hidden inside a `create_react_agent` helper, so every node, edge and state
  transition can be pointed at on a whiteboard.
- The eval harness is the *point* of the repo: prompt changes are scored on a
  fixed golden set, so "grounding reduces hallucinations" is a **measured
  number**, not an assertion.

**Resume-style claim it backs:**

> Built a LangGraph tool-using agent with a 20-case LLM-as-judge eval harness;
> designed prompts with explicit abstention and measured the grounded-answer
> rate delta against a naive baseline; CI with key-free mocked tests.

**What you can say:** "It's a teaching-sized but complete agent: explicit state
graph, real RAG, safety-guarded tools, and an eval harness that treats prompts
like versioned code."

---

## 2. Why it's different

| Typical demo project | This project |
|---|---|
| Uses `create_react_agent()` — the loop is a black box | Builds `StateGraph` explicitly: visible `agent` node, `tools` node, conditional edge, loop-back |
| "Prompt engineering" = vibes | Two prompts (`baseline` vs `grounded`) scored head-to-head on a fixed 20-case set |
| Hallucination reduction claimed, not measured | Three metrics + a **delta** produced by a temperature-0 LLM judge |
| Tests need API keys / network | 27 key-free tests: fake embeddings, scripted chat model, zero network |
| One provider, hard-coded | OpenAI **or** Gemini through the *same* `langchain_openai` clients (OpenAI-compatible endpoint) |
| `eval()` or unrestricted file access in "tools" | AST-whitelisted calculator; path-traversal-guarded document reader |

The three things worth emphasising in an interview:

1. **Inspectable control flow.** "I chose `StateGraph` over the prebuilt helper
   because I wanted to explain the conditional edge and the loop, not just call
   a library."
2. **Eval-driven iteration.** "Without a baseline arm, any claim about
   grounding helping is unfalsifiable. The harness gives me the number."
3. **Failure modes are designed for, not discovered in production.** Refusal
   wording, citation requirement, tool-loop recursion limit, and two tool
   safety guards are all explicit.

---

## 3. What it does (observable behaviour)

The knowledge base is six hand-written Markdown notes in `docs/` (RAG,
chunking, vector search, agents, prompt engineering, LLM evaluation).

1. **Answers from the knowledge base** — "What chunk size does the RAG pipeline
   use?" → calls `search_docs`, reads retrieved chunks, answers with the source
   filename.
2. **Refuses when it can't answer** — "What is the capital of France?" →
   grounded prompt forbids outside knowledge, so it replies exactly:
   `I don't have that information in the provided documents.` **Refusing
   correctly is scored as a success.**
3. **Chains multiple tool calls** — "How many chunks would 10 pages of
   300-character text produce?" → retrieve → calculate → answer (the graph
   loops).
4. **Measures itself** — runs the golden set twice (baseline vs grounded) and
   reports three rates plus the delta.

Three entry points:

```bash
python -m agentlab "Why is overlap used between chunks?"   # one question
python -m agentlab                                          # interactive REPL
python -m evals.run_eval                                    # 20 cases x 2 prompts
```

---

## 4. How it does it — theory + flow of each process

### 4.0 The 10,000-foot view

```
CLI / eval  ->  config (provider + key + models)
                    |
                    v
        +-----------------------+
        |   LangGraph StateGraph|
        |  START -> agent        |
        |          |  ^          |
        |     tool?|  |loop      |
        |          v  |          |
        |        tools           |
        |          |             |
        |          +--> END      |
        +-----------------------+
                    |
        +-----------+-----------+
        |           |           |
    search_docs  read_doc    calculate
        |           |           |
   rag.py:       docs/*.md    AST whitelist
   chunk -> embed -> cosine top-k
```

### 4.1 Process 1 — Startup and configuration (`cli.py`, `config.py`)

**Flow:**
1. `python -m agentlab` runs `__main__.py` → `cli.main()`.
2. `argparse` collects an optional question (no question ⇒ REPL), `--model`,
   and `--prompt` (`current` = grounded, `baseline`).
3. Importing `agentlab.config` calls `_load_dotenv()`, which reads the root
   `.env` (`KEY=value` lines, `#` comments ignored). Real environment variables
   win; `.env` is gitignored.
4. `provider()` resolves `LLM_PROVIDER` if set, else `GEMINI_API_KEY` if set,
   else OpenAI.
5. `chat_kwargs()` / `embedding_kwargs()` build constructor kwargs:
   - Gemini: `api_key`, `base_url=https://generativelanguage.googleapis.com/v1beta/openai/`,
     `http_socket_options=()`; embeddings also `check_embedding_ctx_length=False`.
   - OpenAI: just `model`, with the SDK reading `OPENAI_API_KEY` from env.
6. `DEFAULT_MODEL` / `EMBEDDING_MODEL` are computed at import time from the
   provider: Gemini → `gemini-3.5-flash-lite` / `gemini-embedding-001`;
   OpenAI → `gpt-4.1-mini` / `text-embedding-3-small`.

**Theory / why:** The *adapter* pattern. The rest of the app only knows
"`chat_kwargs()` gives me a client constructor". One config seam means the
whole graph, eval and RAG layer switch provider with one environment variable —
no `if provider == ...` scattered through the code.

**Say:** "I put the provider decision behind a single config module. The app
uses the OpenAI client for both vendors because Gemini exposes an
OpenAI-compatible endpoint — same SDK, same schemas, different base URL."

### 4.2 Process 2 — The agent loop (`agent.py`)

**Flow of one turn:**
1. `run(question, system_prompt, model)` calls `build_graph()`.
2. `make_llm(model)` creates `ChatOpenAI(**chat_kwargs(model), temperature=0)`
   and **binds the tool schemas** with `.bind_tools(TOOLS)`. On Gemini it also
   attaches a custom httpx client (see §4.7).
3. `build_graph()` compiles:
   - `StateGraph(MessagesState)` — state is the full message list.
   - node `agent`: `llm.invoke(state["messages"])` → appends the AI message.
   - node `tools`: `ToolNode(TOOLS)` executes requested tools → appends
     `ToolMessage`s.
   - `START → agent`, conditional edge `tools_condition` after `agent`,
     `tools → agent` loop-back.
4. `graph.invoke(state, {"recursion_limit": 12})` — hard stop against a model
   re-calling tools forever.
5. `run()` extracts `evidence` (all `ToolMessage` contents) and the last AI
   message as the `answer`. Evidence is exactly what the eval judge later sees.

**Two possible routes after the agent node:**

```
last AI message has tool_calls?  --yes--> tools node --> agent node (loop)
                                --no ---> END (final answer)
```

**Theory — ReAct and message-state:**
- **ReAct** = interleaving *reasoning* (the LLM turn) with *acting* (tool calls)
  until a final answer. LangGraph's `tools_condition` is that whole pattern in
  one function: it inspects the last AI message for `tool_calls`.
- **Typed state as a transcript:** `MessagesState` is just `{"messages": [...]}`.
  Because the full history travels with the state, tool results are visible to
  the next model call "for free" — no manual memory plumbing.
- **Why explicit graph:** interviewability and control. `create_react_agent()`
  hides the nodes, edges and loop; here you can point at each one.

**Important bug this project fixed:** binding tools is mandatory. Without
`.bind_tools(TOOLS)` the model never receives tool schemas and can never emit a
`tool_calls` message — the graph simply answers (or abstains) from its own
weights. The original tests missed this because their fake model emitted tool
calls directly, bypassing the binding step.

**Say:** "The graph is the product. RAG, prompts and eval exist to make this
two-node loop correct and measurable. State is the message transcript; the
conditional edge is the ReAct decision."

### 4.3 Process 3 — RAG pipeline (`rag.py`)

**Indexing flow (first search in a process):**
1. `load_documents()` reads all `docs/*.md`.
2. `chunk_text()` splits each into **300-character chunks with 50-character
   overlap**:
   - collapse 3+ newlines, strip;
   - try to end at the last space in the second half of the window (no broken
     words);
   - advance by `end - overlap`, then snap `next_start` forward to a word
     boundary so chunks never start mid-word.
3. `make_embeddings()` builds `OpenAIEmbeddings`/Gemini embedding client;
   `InMemoryVectorStore.add_texts()` embeds all chunks and stores metadata
   `{"source": filename, "chunk": i}`.
4. `_store` caches the index for the process; `reset_store()` clears it in
   tests.

**Query flow (`search_docs` → `similarity_search`):**
1. Embed the query with the **same** embedding model.
2. `InMemoryVectorStore.similarity_search(query, k=4)` scores cosine similarity
   against every stored chunk vector and returns the top 4.
3. Each hit is turned into `{"source": ..., "text": ...}` so answers can cite.

**Theory:**
- **Chunking** trades context breadth vs retrieval precision. Too large ⇒ one
  vector represents many topics; too small ⇒ the surrounding sentence needed to
  answer is missing. Overlap is the classic fix for facts straddling a boundary;
  word-boundary snapping avoids cutting words.
- **Embeddings** map text to dense vectors where semantic similarity becomes
  geometric proximity. `text-embedding-3-small` = 1536 dims; Gemini's
  `gemini-embedding-001` = 3072 dims. The store doesn't care about the number as
  long as indexing and querying use the *same* model.
- **Cosine similarity** = cosine of the angle between query and chunk vectors;
  scale-invariant, the standard scoring function for embeddings.
- **Top-k** is the main recall/precision lever: k=4 keeps the prompt tight but
  can still miss; production systems add HNSW indexes, metadata filtering and
  cross-encoder re-ranking.

**Say:** "The whole RAG path is one file so you can audit the retrieval
decisions. In-memory vector search is the honest choice for six documents —
Qdrant/pgvector are the production cousins."

### 4.4 Process 4 — Tools and their safety (`tools.py`)

| Tool | Flow | Safety / why |
|---|---|---|
| `search_docs(query)` | `similarity_search` → format top-4 blocks with `[i] source: file` | RAG surface; returning filenames enables citations |
| `read_document(filename)` | normalize `\` → `/`, resolve `docs/ + filename`, require target inside `docs/`; unknown file → list available | **Path-traversal guard**: `../` or absolute paths are rejected before reading |
| `calculate(expression)` | `ast.parse(mode="eval")` → recursive walk; only numbers, `+ - * / // % **`, unary `+/-` | **AST whitelist instead of `eval()`** — no imports, attribute access, calls or file I/O are possible |

**Theory:** A tool is just a typed Python function — LangChain derives its JSON
schema from the signature and docstring. Because the model controls the inputs,
every tool is a trust boundary: validate/whitelist at the boundary, never trust
the model. This is why `calculate` walks an AST rather than calling `eval`, and
why `read_document` resolves paths before touching the filesystem.

**Say:** "Tool safety is input validation. The model is an untrusted caller;
the AST whitelist and path guard are the two places where I enforce that."

### 4.5 Process 5 — Prompting (`prompts.py`)

Two prompts:

- **`SYSTEM_PROMPT` (grounded, default):** answer only from tool context; if
  absent, reply *exactly* the abstention sentence; cite the source filename;
  never invent; keep it short.
- **`BASELINE_PROMPT` ("helpful assistant"):** the naive control used only by
  the eval's first arm.

**Theory:** Grounding rules reduce but don't eliminate hallucinations.
Abstention becomes reliable when the **exact refusal wording** is spelled out
(the judge can then also check it deterministically). Telling the model what to
*do* ("answer only from context") beats "do not make things up". Temperature 0
makes the behaviour reproducible, which is a precondition for comparing
prompts. Prompts are versioned and iterated like code — every change is
re-scored on the fixed set.

**Say:** "The baseline prompt is the control group. Without it there's no way
to claim grounding helps — I need the ungrounded number to subtract from."

### 4.6 Process 6 — Eval harness (`evals/run_eval.py`)

**Flow:**
1. Load `dataset.json`: 20 fixed cases — 14 answerable with a short expected
   answer, 6 unanswerable with `expected: "abstain"`.
2. For each prompt variant (`baseline`, `grounded`, or `--only`):
   - For each case: `run(question, system_prompt=...)` → `(answer, evidence)`.
   - `judge()` asks a temperature-0 LLM with a JSON rubric: is the answer
     *grounded* (supported by evidence or a correct refusal), *correct*
     (semantically equivalent / properly refused), *abstained*?
   - `parse_verdict()` extracts the JSON (also handles ```json fences) and
     coerces booleans.
3. `aggregate()` computes three rates: grounded answer rate, answer accuracy,
   abstention accuracy. A limited run with only one question type no longer
   divides by zero.
4. When both arms ran, compute `delta_grounded_rate = grounded − baseline`.
5. Write `evals/results/results.json` (run metadata, summary, per-row verdicts)
   and print the summary.

**Theory — why three metrics and LLM-as-judge:**
- Exact-string matching can't judge free-text, so a judge scores against a
  rubric. The rubric is decomposed into yes/no questions to reduce subjectivity.
- The three metrics **catch each other's failure modes**: a model that always
  abstains scores 100% abstention but 0% accuracy; a confident model can score
  accuracy but fail groundedness. Only the combination is meaningful.
- **Judge caveats:** judges favour verbose answers and share blind spots with
  the agent's model family — spot-check a sample by hand.
- **Purpose:** prompt *regression testing*. Run before/after every prompt
  change; never ship a change that lowers the numbers.

**Say:** "The delta is the number on the resume. It's measured on a frozen
golden set, so runs stay comparable over time."

### 4.7 Process 7 — Gemini through the OpenAI client (`config.py`, `gemini.py`)

**Flow:** with `GEMINI_API_KEY` set, `ChatOpenAI` and `OpenAIEmbeddings` are
pointed at Gemini's OpenAI-compatible `/v1beta/openai` endpoint. Three quirks
are handled:

1. **No tool binding:** fixed by `.bind_tools(TOOLS)` in `make_llm()` (see §4.2).
2. **Embeddings 501:** `OpenAIEmbeddings` sends token-ID arrays by default
   (`check_embedding_ctx_length=True`); Gemini rejects those with HTTP 501, so
   config sets `check_embedding_ctx_length=False` to send plain text.
3. **`thought_signature`:** Gemini 3.x returns a signature inside
   `extra_content.google` on every function call and requires it back on the
   next turn; `langchain_openai` drops that field when converting to
   `AIMessage`. `gemini.py` installs httpx event hooks that:
   - `on_response`: cache each signature keyed by tool-call id;
   - `on_request`: re-inject remembered signatures into assistant
     `tool_calls` in the outgoing JSON body.
   This keeps LangGraph and the OpenAI client unaware of the detail.

**Theory:** an *adapter at the transport layer*. Instead of forking the agent
for a second vendor, bridge the vendor-specific field where the raw HTTP
request/response is available. The client, graph and eval code stay identical.

**Say:** "Same SDK, same schemas, different endpoint. I only had to bridge two
wire-level differences and one tool-binding bug."

### 4.8 Process 8 — Tests and CI

- 27 offline tests: chunking (word boundaries, overlap), vector ranking with a
  deterministic bag-of-words fake embedding, tool safety (path traversal, AST
  whitelist), graph loop with a scripted fake chat model, eval math and judge
  parsing, provider selection, and thought-signature transformation.
- `ruff check .` and `pytest` run on every push/PR in GitHub Actions
  (Python 3.12). No secrets — forks and PRs work.
- The fakes test *plumbing and safety*; semantic retrieval quality is only
  claimed where it is actually measured: the live eval.

**Say:** "CI is intentionally key-free so it works on forks — the tests were
designed around fakes, not around a secret."

---

## 5. Technology map — what goes where and why

| Technology | Used in | Why |
|---|---|---|
| **LangGraph** (`StateGraph`, `MessagesState`, `ToolNode`, `tools_condition`) | `agent.py` | Explicit, inspectable agent loop; message history as state |
| **LangChain Core** (messages, `Embeddings`, `BaseChatModel`) | all modules | Common interfaces; fakes can be swapped for real clients |
| **langchain-openai** (`ChatOpenAI`, `OpenAIEmbeddings`) | `agent.py`, `rag.py`, `evals/` | One client for both OpenAI and Gemini's compatible endpoint |
| **OpenAI `gpt-4.1-mini`** (default when no Gemini key) | chat + judge | Cheap, fast, temperature 0 for reproducibility |
| **Gemini `gemini-3.5-flash-lite` + `gemini-embedding-001`** (default with Gemini key) | chat + embeddings | Free-tier friendly; fast; same OpenAI client |
| **httpx event hooks** | `gemini.py` | Carry Gemini's `thought_signature` across turns without touching graph code |
| **NumPy / `InMemoryVectorStore`** | `rag.py` | Zero-infrastructure cosine top-k over a tiny corpus |
| **Python `ast`, `operator`, `pathlib`** | `tools.py` | AST-whitelisted arithmetic and resolved-path guards |
| **pytest, ruff** | `tests/`, CI | Offline verification and lint on every push |
| **argparse** | `cli.py` | One-shot question, REPL, prompt/model flags |
| **JSON** (`dataset.json`, `results.json`, `.env`) | eval + config | Human-reviewable golden set, results, local config |

---

## 6. Interview Q&A — likely questions and strong answers

**Q: Why an agent instead of plain RAG?**
A: A single retrieve-then-generate call is cheaper and easier to evaluate, so
it should be the default. Here some questions need *multiple* interdependent
steps (retrieve a number, then compute with it) and some need a direct file
read instead of search — that's what justifies the tool loop. The graph makes
the loop inspectable.

**Q: Explain `tools_condition` and the recursion limit.**
A: After every agent turn the conditional edge checks the last AI message for
`tool_calls`. If present → `ToolNode` executes them and loops back to the agent;
if absent → `END`. `recursion_limit=12` stops runaway tool loops, a real failure
mode where a model re-calls a tool forever.

**Q: How do you prevent hallucination?**
A: Three layers: retrieval supplies evidence, the grounded prompt restricts
answers to that evidence with an exact abstention sentence, and the eval
measures whether it actually works (grounded rate + abstention accuracy +
answer accuracy together). Grounding reduces, not eliminates, hallucinations.

**Q: Why an LLM judge instead of exact match?**
A: Answers are free text, so string equality is meaningless. The judge sees
question, evidence, answer and a rubric of yes/no questions, and returns JSON.
Its weaknesses (verbosity bias, shared blind spots) are mitigated by rubric
decomposition and manual spot-checks.

**Q: Why are the tests key-free?**
A: Fakes make them deterministic and fast, and CI runs on forks/PRs with no
secrets. They verify plumbing and safety, not semantic quality — that's what
the live eval is for.

**Q: What is the biggest limitation?**
A: In-memory store rebuilt per process (no persistence), single-turn only (no
checkpointer/multi-turn memory), judge is the same model family as the agent,
and the free-tier Gemini embedding quota can rate-limit repeated index builds.
Know these before an interviewer asks.

**Q: How did you support two providers without duplicating the app?**
A: One config seam returns constructor kwargs, and a transport-level hook
bridges Gemini's `thought_signature`. The graph, tools, prompts and eval code
are identical for both.

---

## 7. File map (quick orientation)

```
ai-agent-lab/
├── agentlab/
│   ├── __main__.py     # python -m agentlab entry
│   ├── cli.py          # argparse: question / REPL / --prompt / --model
│   ├── config.py       # provider, keys, dotenv, model + client kwargs
│   ├── agent.py        # StateGraph, make_llm (binds tools), make_judge_llm, run()
│   ├── gemini.py       # thought_signature capture/inject via httpx hooks
│   ├── rag.py          # chunk, embed, in-memory vector search
│   ├── tools.py        # search_docs, read_document, calculate + TOOLS
│   └── prompts.py      # grounded vs baseline prompt
├── docs/               # 6 Markdown notes = the knowledge base
├── evals/
│   ├── dataset.json    # 20-case golden set (14 answerable / 6 unanswerable)
│   └── run_eval.py     # baseline vs grounded x LLM judge -> results.json
├── tests/              # 27 key-free tests
├── .github/workflows/ci.yml
├── requirements*.txt, Makefile, pyproject.toml
├── INTERVIEW_GUIDE.md  # this document
└── .env (gitignored)   # GEMINI_API_KEY / OPENAI_API_KEY, auto-loaded
```

## 8. Commands cheat sheet

```bash
source .venv/bin/activate          # env already created in this workspace
python -m agentlab "..."           # one question (Gemini via .env)
python -m agentlab                 # interactive REPL
python -m agentlab --prompt baseline "..."   # naive control prompt
python -m evals.run_eval --limit 5 # eval smoke run
pytest                             # 27 offline tests
ruff check .                       # lint
make ask Q="..."                   # Makefile shortcut
```

**Closing line you can use:** "The interesting part isn't that it calls an
LLM — it's that every decision is explicit and measured: the graph you can
draw, the retrieval you can inspect, the tools you can audit, and the eval
number you can defend."

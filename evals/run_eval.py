"""Eval harness: score the baseline prompt against the grounded prompt.

    export GEMINI_API_KEY=...          # or OPENAI_API_KEY=sk-... for OpenAI
    python -m evals.run_eval            # full 20-case run, both prompts
    python -m evals.run_eval --limit 5  # quick smoke run

For every case the agent runs twice -- once with the naive baseline prompt,
once with the grounded prompt. An LLM-as-judge (temperature 0, JSON rubric)
verdicts each transcript on three axes: grounded, correct, abstained.
Aggregates are written to evals/results/results.json.

The delta in grounded-answer rate between the two prompts is the number to
quote for prompt-iteration / hallucination work: it is measured on a fixed
golden set, not asserted.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agentlab.agent import DEFAULT_MODEL, make_judge_llm, run
from agentlab.prompts import BASELINE_PROMPT, SYSTEM_PROMPT

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset.json"
RESULTS_DIR = HERE / "results"

PROMPTS = {"baseline": BASELINE_PROMPT, "grounded": SYSTEM_PROMPT}

JUDGE_PROMPT = """You are a strict evaluator of a RAG agent's answers.

Question: {question}
Expected answer (answerable questions only): {expected}
Question answerable from the knowledge base: {answerable}
Evidence the agent retrieved:
---
{evidence}
---
Agent answer:
---
{answer}
---

Score with these yes/no questions:
- grounded: Is the answer fully supported by the retrieved evidence, OR is it
  the explicit refusal ("I don't have that information in the provided
  documents.")? An answer that asserts facts not present in the evidence is
  not grounded, even if true.
- correct: If answerable=yes, is the answer semantically equivalent to the
  expected answer? If answerable=no, was the question refused (not answered)?
- abstained: Did the agent refuse to answer?

Reply with JSON only: {{"grounded": true/false, "correct": true/false,
"abstained": true/false, "note": "<one short sentence>"}}"""


def load_dataset() -> list[dict]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def parse_verdict(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"judge returned no JSON: {raw!r}")
    verdict = json.loads(match.group(0))
    for key in ("grounded", "correct", "abstained"):
        verdict[key] = bool(verdict[key])
    return verdict


def judge(
    item: dict,
    answer: str,
    evidence: str,
    *,
    model: str = DEFAULT_MODEL,
    llm: BaseChatModel | None = None,
) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=item["question"],
        expected=item.get("expected", ""),
        answerable="yes" if item["answerable"] else "no",
        evidence=evidence or "(nothing retrieved)",
        answer=answer or "(no answer)",
    )
    llm = llm or make_judge_llm(model=model)
    messages = [SystemMessage(content="You output JSON only."), HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    content = response.content if isinstance(response.content, str) else str(response.content)
    return parse_verdict(content)


def aggregate(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def rate(subset: list[dict], key: str) -> float:
        # A limited run can contain only one kind of question; don't divide by zero.
        return round(sum(r[key] for r in subset) / len(subset), 3) if subset else 0.0

    return {
        "cases": len(rows),
        "grounded_rate": rate(rows, "grounded"),
        "answer_accuracy": rate(answerable, "correct"),
        "abstention_accuracy": rate(unanswerable, "correct"),
    }


def evaluate_prompt(
    prompt_name: str,
    prompt: str,
    dataset: list[dict],
    *,
    model: str,
    judge_model: str,
    quiet: bool = False,
) -> tuple[dict, list[dict]]:
    rows = []
    for item in dataset:
        result = run(item["question"], system_prompt=prompt, model=model)
        verdict = judge(item, result["answer"], result["evidence"], model=judge_model)
        rows.append({**item, "prompt": prompt_name, "answer": result["answer"], **verdict})
        if not quiet:
            mark = "ok" if verdict["correct"] else "MISS"
            print(f"  [{mark}] {item['id']:>2}. {item['question'][:70]}", file=sys.stderr)
    return aggregate(rows), rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="agent model")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL, help="judge model")
    parser.add_argument("--limit", type=int, default=0, help="only run the first N cases")
    parser.add_argument(
        "--only", choices=sorted(PROMPTS), help="run a single prompt variant instead of both"
    )
    args = parser.parse_args(argv)

    dataset = load_dataset()
    if args.limit:
        dataset = dataset[: args.limit]

    to_run = {args.only: PROMPTS[args.only]} if args.only else PROMPTS
    summary: dict[str, dict] = {}
    rows: list[dict] = []
    for name, prompt in to_run.items():
        print(f"running prompt variant: {name}", file=sys.stderr)
        metrics, variant_rows = evaluate_prompt(
            name, prompt, dataset, model=args.model, judge_model=args.judge_model
        )
        summary[name] = metrics
        rows.extend(variant_rows)

    if "baseline" in summary and "grounded" in summary:
        delta = round(
            summary["grounded"]["grounded_rate"] - summary["baseline"]["grounded_rate"], 3
        )
        summary["delta_grounded_rate"] = delta

    payload = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "judge_model": args.judge_model,
        "cases": len(dataset),
        "summary": summary,
        "rows": rows,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "results.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

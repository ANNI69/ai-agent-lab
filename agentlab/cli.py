"""Interactive CLI.

    export GEMINI_API_KEY=...        # Gemini via its OpenAI-compatible endpoint
    # or: export OPENAI_API_KEY=sk-...  # OpenAI
    python -m agentlab "What chunk size does the RAG pipeline use?"

    # If your Gemini key is stored in OPENAI_API_KEY instead:
    LLM_PROVIDER=gemini python -m agentlab "..."
"""

from __future__ import annotations

import argparse
import sys

from agentlab.agent import DEFAULT_MODEL, run
from agentlab.prompts import BASELINE_PROMPT, SYSTEM_PROMPT

PROMPTS = {"current": SYSTEM_PROMPT, "baseline": BASELINE_PROMPT}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentlab", description="Run the LangGraph agent")
    parser.add_argument("question", nargs="*", help="question to ask (omit for a REPL)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--prompt", choices=sorted(PROMPTS), default="current", help="prompt variant to run"
    )
    args = parser.parse_args(argv)

    if args.question:
        result = run(" ".join(args.question), system_prompt=PROMPTS[args.prompt], model=args.model)
        print(result["answer"])
        return 0

    print("ai-agent-lab REPL — empty line or Ctrl-D to exit")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        result = run(question, system_prompt=PROMPTS[args.prompt], model=args.model)
        print(result["answer"])


if __name__ == "__main__":
    sys.exit(main())

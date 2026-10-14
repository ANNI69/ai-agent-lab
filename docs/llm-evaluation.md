# LLM Evaluation

An LLM application is only as good as the eval that catches its
regressions. Three metrics are tracked in this repository's harness.

Grounded answer rate measures whether each answer is supported by the
retrieved context, or is a correct abstention when the context does not
contain the answer. Ungrounded answers are hallucinations.

Answer accuracy measures whether answerable questions received the correct
answer, compared against a short expected answer.

Abstention accuracy measures whether unanswerable questions were refused
instead of answered. A model that always abstains scores perfectly on
abstention and badly on accuracy, so the three metrics are read together.

The harness runs a fixed 20-question golden set (14 answerable, 6
unanswerable) through the agent twice: once with a naive baseline prompt
and once with the grounded prompt. An LLM-as-judge with temperature 0
scores each transcript against a rubric, because exact string matching
cannot judge natural-language answers.

LLM-as-judge is itself imperfect: judges prefer verbose answers and can
share the model family's blind spots, so the rubric is written as explicit
yes/no questions and a sample of verdicts is spot-checked by hand.

The point of the harness is prompt regression testing: run it before and
after every prompt change, and never ship a change that lowers the numbers.

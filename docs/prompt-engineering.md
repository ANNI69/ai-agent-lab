# Prompt Engineering

The system prompt is where retrieval behaviour is actually decided. A
grounded prompt states the rule that answers must come only from the
retrieved context, tells the model to cite the source filename, and gives an
explicit abstention instruction for when the context does not contain the
answer. Models comply with abstention instructions far more reliably when
the required refusal wording is spelled out.

Grounding rules alone do not eliminate hallucinations; they reduce them.
The failure modes that remain are: the model answering from outside
knowledge anyway, answering a question the retrieval missed, or fabricating
a citation for a real fact. Each needs its own counter-measure -- strict
instructions, better retrieval, and forced citation formatting respectively.

Other levers: temperature 0 for deterministic, reproducible output on
extraction and evaluation tasks; few-shot examples when the output format is
strict; and telling the model what to do rather than what not to do ("answer
only from context" beats "do not make things up").

Prompts should be versioned and iterated like code. Because a change that
fixes one failure mode can break another, every prompt change is re-scored
against a fixed evaluation set before it ships -- which is what the eval
harness in this repository does.

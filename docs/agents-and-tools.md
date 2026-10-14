# Agents and Tools

An LLM agent is a model wrapped in a loop: the model chooses a tool, the
runtime executes it, the result is fed back, and the model decides whether
to act again or answer. The ReAct pattern interleaves this reasoning with
acting until the model produces a final answer.

LangGraph expresses this loop as a state graph. The state is a typed object
carried between nodes (in these projects, a list of chat messages). Nodes
are functions that update the state: an "agent" node that calls the chat
model, and a "tools" node that executes tool calls. Edges connect the nodes,
and conditional edges route on logic -- after the agent node, a condition
checks whether the last message contains tool calls and routes to the tools
node or to END.

ai-agent-lab exposes three tools. search_docs runs top-k vector search over
the chunked knowledge base. read_document reads one document by filename,
with path traversal blocked so the agent cannot escape the knowledge base.
calculate evaluates arithmetic through a whitelisted AST walk rather than
eval, so no code execution is possible.

Agents are worth the extra moving parts only when a request needs multiple
interdependent lookups. A single retrieval followed by one generation (plain
RAG) is cheaper, faster, and easier to evaluate than an agent loop, so the
default should be the simplest architecture that answers the question.

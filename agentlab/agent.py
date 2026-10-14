"""The LangGraph agent: a two-node state graph (agent <-> tools).

Built explicitly with StateGraph rather than a prebuilt helper so the
control flow -- agent node, conditional tool dispatch, loop back -- is
visible and interview-explainable.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentlab.prompts import SYSTEM_PROMPT
from agentlab.tools import TOOLS

DEFAULT_MODEL = "gpt-4.1-mini"


def make_llm(model: str = DEFAULT_MODEL) -> BaseChatModel:
    """Chat model factory (kept separate so tests can swap in a fake)."""
    return ChatOpenAI(model=model, temperature=0)


def build_graph(system_prompt: str = SYSTEM_PROMPT, model: str = DEFAULT_MODEL):
    """Compile the agent -> tools loop."""
    llm = make_llm(model)

    def agent_node(state: MessagesState):
        return {"messages": [llm.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def run(
    question: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Run one question through the agent.

    Returns the final answer plus the tool evidence (retrieved chunks /
    tool outputs) that grounded it -- the evidence the eval judge scores.
    """
    graph = build_graph(system_prompt=system_prompt, model=model)
    state = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
    }
    result = graph.invoke(state, {"recursion_limit": 12})
    messages = result["messages"]
    evidence = "\n---\n".join(
        m.content for m in messages if isinstance(m, ToolMessage) and isinstance(m.content, str)
    )
    answer = next(
        (m.content for m in reversed(messages) if getattr(m, "type", "") == "ai" and m.content),
        "",
    )
    return {"answer": answer, "evidence": evidence, "messages": messages}

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentlab.config import chat_kwargs, default_chat_model, provider
from agentlab.gemini import gemini_http_client
from agentlab.prompts import SYSTEM_PROMPT
from agentlab.tools import TOOLS

DEFAULT_MODEL = default_chat_model()


def make_llm(model: str = DEFAULT_MODEL) -> BaseChatModel:
    kwargs = chat_kwargs(model)
    if provider() == "gemini":
        kwargs["http_client"] = gemini_http_client()
    return ChatOpenAI(**kwargs, temperature=0).bind_tools(TOOLS)


def make_judge_llm(model: str = DEFAULT_MODEL) -> BaseChatModel:
    return ChatOpenAI(**chat_kwargs(model), temperature=0)


def build_graph(system_prompt: str = SYSTEM_PROMPT, model: str = DEFAULT_MODEL):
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

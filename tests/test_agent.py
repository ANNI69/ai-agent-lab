"""Graph-level tests with a scripted fake model -- no API key needed."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

import agentlab.agent as agent_mod
from agentlab.agent import build_graph, run
from agentlab.prompts import BASELINE_PROMPT, SYSTEM_PROMPT


def test_graph_compiles_with_fake_model(monkeypatch):
    monkeypatch.setattr(
        agent_mod, "make_llm", lambda model="m": FakeMessagesListChatModel(responses=[])
    )
    graph = build_graph()
    assert graph is not None


def test_agent_calls_tool_then_answers(monkeypatch):
    scripted = FakeMessagesListChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "calculate", "args": {"expression": "6 * 7"}, "id": "call_1"}
                ],
            ),
            AIMessage(content="6 * 7 = 42"),
        ]
    )
    monkeypatch.setattr(agent_mod, "make_llm", lambda model="m": scripted)

    result = run("What is 6 times 7?")

    assert result["answer"] == "6 * 7 = 42"
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and "42" in tool_msgs[0].content


def test_system_prompt_is_injected(monkeypatch):
    seen = {}

    class CaptureModel(FakeMessagesListChatModel):
        def invoke(self, input, config=None, **kwargs):
            seen["messages"] = input
            return super().invoke(input, config, **kwargs)

    monkeypatch.setattr(agent_mod, "make_llm", lambda model="m": CaptureModel(responses=[]))
    try:
        run("hi")
    except Exception:
        pass  # empty scripted list may raise; we only care what the model saw
    assert seen["messages"][0].content == SYSTEM_PROMPT


def test_baseline_prompt_differs_from_grounding_prompt():
    assert BASELINE_PROMPT != SYSTEM_PROMPT
    assert "only from the context" in SYSTEM_PROMPT.lower()
    assert "i don't have that information" in SYSTEM_PROMPT.lower()

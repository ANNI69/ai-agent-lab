"""Thought-signature bridge tests -- offline, pure data transformations."""

from agentlab.gemini import capture_thought_signatures, inject_thought_signatures


def test_capture_signature():
    store = {}
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "extra_content": {"google": {"thought_signature": "sig-1"}},
                        }
                    ]
                }
            }
        ]
    }
    capture_thought_signatures(payload, store)
    assert store == {"call_1": "sig-1"}


def test_inject_signature_once():
    store = {"call_1": "sig-1"}
    body = {
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {}}]}
        ]
    }
    assert inject_thought_signatures(body, store) is True
    call = body["messages"][0]["tool_calls"][0]
    assert call["extra_content"]["google"]["thought_signature"] == "sig-1"
    assert inject_thought_signatures(body, store) is False


def test_unknown_call_is_untouched():
    body = {"messages": [{"tool_calls": [{"id": "call_9"}]}]}
    assert inject_thought_signatures(body, {}) is False
    assert "extra_content" not in body["messages"][0]["tool_calls"][0]

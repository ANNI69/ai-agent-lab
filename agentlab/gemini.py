"""Bridge Gemini's `thought_signature` through the OpenAI-compatible client.

Gemini 3.x attaches a ``thought_signature`` to each function call inside
``extra_content.google``. It must be sent back unchanged on the next request;
otherwise the API replies 400 ("Function call is missing a thought_signature").

``langchain_openai`` converts tool calls into ``AIMessage.tool_calls`` and drops
that field, so we capture it from raw responses and re-inject it into raw
requests via httpx event hooks. This keeps LangGraph and the OpenAI client
completely unaware of the detail.
"""

from __future__ import annotations

import json

import httpx


def capture_thought_signatures(payload: dict, store: dict[str, str]) -> None:
    """Remember each tool call's signature, keyed by its call id."""
    for choice in payload.get("choices", []):
        message = choice.get("message") or {}
        for call in message.get("tool_calls") or []:
            google = (call.get("extra_content") or {}).get("google") or {}
            signature = google.get("thought_signature")
            if signature and call.get("id"):
                store[call["id"]] = signature


def inject_thought_signatures(body: dict, store: dict[str, str]) -> bool:
    """Add remembered signatures to tool calls in an outgoing request body.

    Returns True when the body was modified.
    """
    changed = False
    for message in body.get("messages", []):
        for call in message.get("tool_calls") or []:
            signature = store.get(call.get("id"))
            google = (call.get("extra_content") or {}).get("google") or {}
            if signature and not google.get("thought_signature"):
                call["extra_content"] = {"google": {"thought_signature": signature}}
                changed = True
    return changed


def gemini_http_client() -> httpx.Client:
    """httpx client that carries thought signatures across turns."""
    store: dict[str, str] = {}

    def on_request(request: httpx.Request) -> None:
        try:
            body = json.loads(request.content)
        except (ValueError, AttributeError):
            return
        if inject_thought_signatures(body, store):
            new_content = json.dumps(body).encode()
            request.stream = httpx.ByteStream(new_content)
            request._content = new_content  # noqa: SLF001 - httpx offers no content setter
            request.headers["content-length"] = str(len(new_content))

    def on_response(response: httpx.Response) -> None:
        if response.status_code != 200 or "text/event-stream" in response.headers.get(
            "content-type", ""
        ):
            return
        response.read()  # hooks run before the body is consumed; cache it for the SDK too
        try:
            payload = response.json()
        except ValueError:
            return
        capture_thought_signatures(payload, store)

    return httpx.Client(event_hooks={"request": [on_request], "response": [on_response]})

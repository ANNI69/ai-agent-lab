"""Provider configuration: OpenAI or Gemini, both via the OpenAI client.

The whole app uses ``langchain_openai``'s ``ChatOpenAI`` and ``OpenAIEmbeddings``.
For OpenAI they talk to the official API; for Gemini they talk to Google's
OpenAI-compatible endpoint (``/v1beta/openai``). Nothing else in the codebase
needs to know which provider is active.

Select a provider with environment variables:

    GEMINI_API_KEY=...            # selects Gemini (recommended)
    OPENAI_API_KEY=...            # selects OpenAI when GEMINI_API_KEY is absent
    LLM_PROVIDER=gemini|openai    # explicit override of the above
    GEMINI_MODEL=...              # override the Gemini chat model
    GEMINI_EMBEDDING_MODEL=...    # override the Gemini embedding model
    OPENAI_BASE_URL=...           # optional custom endpoint override

If you keep a Gemini key in ``OPENAI_API_KEY``, set ``LLM_PROVIDER=gemini`` and
it will be reused as the Gemini credential.
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    """Load KEY=value lines from the repo's .env without extra dependencies.

    Real environment variables always win; .env is just a convenience for
    local runs (it is gitignored).
    """
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


_load_dotenv()

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
GEMINI_DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
OPENAI_DEFAULT_CHAT_MODEL = "gpt-4.1-mini"
OPENAI_DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def provider() -> str:
    """Resolve the active provider from explicit config, then keys."""
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit in {"gemini", "openai"}:
        return explicit
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "openai"


def default_chat_model() -> str:
    """Default chat model for the active provider (no key required)."""
    if provider() == "gemini":
        return os.getenv("GEMINI_MODEL") or GEMINI_DEFAULT_CHAT_MODEL
    return os.getenv("OPENAI_MODEL") or OPENAI_DEFAULT_CHAT_MODEL


def default_embedding_model() -> str:
    """Default embedding model for the active provider (no key required)."""
    if provider() == "gemini":
        return os.getenv("GEMINI_EMBEDDING_MODEL") or GEMINI_DEFAULT_EMBEDDING_MODEL
    return os.getenv("OPENAI_EMBEDDING_MODEL") or OPENAI_DEFAULT_EMBEDDING_MODEL


def _gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "Gemini selected but no API key found. Set GEMINI_API_KEY "
            "(or OPENAI_API_KEY with LLM_PROVIDER=gemini)."
        )
    return key


def chat_kwargs(model: str | None = None) -> dict:
    """Constructor kwargs for ``ChatOpenAI``."""
    kwargs: dict = {"model": model or default_chat_model()}
    if provider() == "gemini":
        kwargs.update(
            api_key=_gemini_key(),
            base_url=os.getenv("OPENAI_BASE_URL") or GEMINI_BASE_URL,
            # Our custom httpx client handles the proxy/socket setup itself.
            http_socket_options=(),
        )
    return kwargs


def embedding_kwargs(model: str | None = None) -> dict:
    """Constructor kwargs for ``OpenAIEmbeddings``.

    Gemini's OpenAI-compatible endpoint rejects the token-ID arrays that
    ``OpenAIEmbeddings`` sends by default (HTTP 501), so disable that context
    length optimization and send plain text strings instead.
    """
    kwargs: dict = {"model": model or default_embedding_model()}
    if provider() == "gemini":
        kwargs.update(
            api_key=_gemini_key(),
            base_url=os.getenv("OPENAI_BASE_URL") or GEMINI_BASE_URL,
            check_embedding_ctx_length=False,
        )
    return kwargs

"""Provider selection tests -- no real keys or network needed."""

import pytest

import agentlab.config as config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "LLM_PROVIDER",
        "OPENAI_BASE_URL",
        "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "OPENAI_MODEL",
        "OPENAI_EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_openai_is_default_without_keys():
    assert config.provider() == "openai"
    assert config.default_chat_model() == "gpt-4.1-mini"
    assert config.default_embedding_model() == "text-embedding-3-small"
    assert config.chat_kwargs("m") == {"model": "m"}
    assert config.embedding_kwargs("e") == {"model": "e"}


def test_gemini_key_selects_gemini_endpoint(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    assert config.provider() == "gemini"
    assert config.default_chat_model() == "gemini-3.5-flash-lite"
    assert config.default_embedding_model() == "gemini-embedding-001"

    chat = config.chat_kwargs("m")
    assert chat["model"] == "m"
    assert chat["api_key"] == "fake-gemini-key"
    assert chat["base_url"] == config.GEMINI_BASE_URL
    assert chat["http_socket_options"] == ()
    embedding = config.embedding_kwargs("e")
    assert embedding["api_key"] == "fake-gemini-key"
    assert embedding["check_embedding_ctx_length"] is False


def test_explicit_gemini_reuses_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "gemini-key-in-openai-var")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert config.chat_kwargs("m")["api_key"] == "gemini-key-in-openai-var"


def test_model_overrides(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("GEMINI_MODEL", "my-chat-model")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "my-embedding-model")
    assert config.chat_kwargs()["model"] == "my-chat-model"
    assert config.embedding_kwargs()["model"] == "my-embedding-model"


def test_gemini_without_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.chat_kwargs()

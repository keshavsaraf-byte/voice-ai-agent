from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from backend import config as cfg_mod
from backend.agent import executor as exec_mod
from backend.agent.executor import _pop_complete_sentences
from backend.llm import model as model_mod
from backend.speech.tts import clean_text_for_speech
from backend.tools.datetime_tool import get_current_datetime


class _ToolBindableFakeChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_clean_text_for_speech_strips_markdown_and_urls():
    raw = "## Summary\n- **Paris** is the capital of France. See [wiki](https://en.wikipedia.org/wiki/Paris) and https://example.com"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "##" not in cleaned
    assert "https://" not in cleaned
    assert "Paris is the capital of France." in cleaned
    assert "wiki" in cleaned


def test_sentence_splitter_buffers_short_abbreviations():
    ready, rem = _pop_complete_sentences("Dr. Smith lives in Paris. He works at the lab")
    assert ready == ["Dr. Smith lives in Paris."]
    assert rem == "He works at the lab"


def test_datetime_tool_output():
    out = get_current_datetime()
    assert "Local date and time:" in out
    assert "ISO UTC:" in out


def test_agent_run_stream_and_reset_session(monkeypatch):
    fake_llm = _ToolBindableFakeChatModel(
        messages=iter([
            AIMessage(content="First answer from assistant. Second sentence here."),
            AIMessage(content="Follow-up answer using history."),
        ])
    )
    exec_mod.get_agent.cache_clear()
    monkeypatch.setattr(exec_mod, "get_llm", lambda: fake_llm)

    out = exec_mod.run_agent("Hello", session_id="test-sess")
    assert out["response"] == "First answer from assistant. Second sentence here."

    events = list(exec_mod.stream_agent_events("Follow up", session_id="test-sess"))
    ev_types = [e["type"] for e in events]
    assert "token" in ev_types
    assert "sentence" in ev_types
    assert ev_types[-1] == "done"
    assert events[-1]["response"] == "Follow-up answer using history."

    exec_mod.reset_session("test-sess")
    exec_mod.get_agent.cache_clear()


def test_llm_auto_switches_to_groq_when_key_set(monkeypatch):
    monkeypatch.setattr(cfg_mod, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(cfg_mod, "GROQ_API_KEY", "gsk_test_123")
    monkeypatch.setattr(cfg_mod, "OPENAI_API_KEY", "")
    monkeypatch.setattr(cfg_mod, "GEMINI_API_KEY", "")

    spec = model_mod.resolve_llm_config()
    assert spec["provider"] == "groq"
    assert spec["base_url"] == model_mod.GROQ_BASE_URL
    assert spec["model"] == cfg_mod.GROQ_MODEL

    model_mod.get_llm.cache_clear()
    llm = model_mod.get_llm()
    assert type(llm).__name__ == "ChatOpenAI"
    model_mod.get_llm.cache_clear()


def test_llm_falls_back_to_ollama_without_keys(monkeypatch):
    monkeypatch.setattr(cfg_mod, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(cfg_mod, "GROQ_API_KEY", "")
    monkeypatch.setattr(cfg_mod, "OPENAI_API_KEY", "")
    monkeypatch.setattr(cfg_mod, "GEMINI_API_KEY", "")

    spec = model_mod.resolve_llm_config()
    assert spec["provider"] == "ollama"
    assert spec["model"] == cfg_mod.OLLAMA_MODEL


def test_eager_splitter_releases_first_clause_early():
    text = "Paris is the capital of France, and it sits on the Seine"
    ready, rem = _pop_complete_sentences(text, eager=True)
    assert ready == ["Paris is the capital of France,"]
    assert rem == "and it sits on the Seine"
    # Short fragments are never spoken on their own.
    assert _pop_complete_sentences("Sure, here is the quick answer to your question", eager=True)[0] == []


def test_eager_splitter_cuts_long_unpunctuated_text():
    text = "this is a long run of words without any punctuation at all that keeps going on and on"
    ready, rem = _pop_complete_sentences(text, eager=True)
    assert len(ready) == 1 and 30 <= len(ready[0]) <= 56
    assert (ready[0] + " " + rem).split() == text.split()

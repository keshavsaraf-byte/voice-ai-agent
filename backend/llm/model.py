from functools import lru_cache
from langchain_openai import ChatOpenAI
from backend import config

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def resolve_llm_config() -> dict:
    """Resolve the active LLM provider and model based on LLM_PROVIDER and .env API keys."""
    provider = (config.LLM_PROVIDER or "auto").strip().lower()

    if provider == "auto":
        if config.GROQ_API_KEY:
            provider = "groq"
        elif config.OPENAI_API_KEY:
            provider = "openai"
        elif config.GEMINI_API_KEY:
            provider = "gemini"
        else:
            provider = "ollama"

    if provider == "groq":
        if not config.GROQ_API_KEY:
            raise ValueError("LLM_PROVIDER=groq requires GROQ_API_KEY in .env.")
        return {
            "provider": "groq",
            "model": config.GROQ_MODEL,
            "api_key": config.GROQ_API_KEY,
            "base_url": GROQ_BASE_URL,
            "mode": "cloud",
        }

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise ValueError("LLM_PROVIDER=openai requires OPENAI_API_KEY in .env.")
        return {
            "provider": "openai",
            "model": config.OPENAI_MODEL,
            "api_key": config.OPENAI_API_KEY,
            "base_url": None,
            "mode": "cloud",
        }

    if provider == "gemini":
        if not config.GEMINI_API_KEY:
            raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY in .env.")
        return {
            "provider": "gemini",
            "model": config.GEMINI_MODEL,
            "api_key": config.GEMINI_API_KEY,
            "base_url": GEMINI_OPENAI_BASE_URL,
            "mode": "cloud",
        }

    if provider == "ollama":
        return {
            "provider": "ollama",
            "model": config.OLLAMA_MODEL,
            "api_key": None,
            "base_url": config.OLLAMA_BASE_URL,
            "mode": "local",
        }

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Use auto, groq, openai, gemini, or ollama.")


@lru_cache(maxsize=1)
def get_llm():
    """Return a cached LangChain chat model (Groq/OpenAI/Gemini if keyed, else local Ollama)."""
    spec = resolve_llm_config()
    if spec["provider"] == "ollama":
        from langchain_ollama import ChatOllama  # local use only; not installed on Vercel

        return ChatOllama(
            model=spec["model"],
            base_url=spec["base_url"],
            temperature=0.2,
        )

    kwargs = {
        "model": spec["model"],
        "api_key": spec["api_key"],
        "temperature": 0.2,
    }
    if spec["base_url"]:
        kwargs["base_url"] = spec["base_url"]
    return ChatOpenAI(**kwargs)

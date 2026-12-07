from functools import lru_cache
import re
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from backend.agent.tools import TOOLS
from backend.config import AGENT_MAX_STEPS
from backend.llm.model import get_llm

SYSTEM_PROMPT = (
    "You are a fast, accurate, voice-first AI assistant.\n"
    "Guidelines:\n"
    "- Answer directly and naturally in clear spoken English unless the user asks for another style or detail.\n"
    "- Keep most replies concise (2 to 4 sentences) so they sound great when read aloud, while still giving complete, accurate facts.\n"
    "- Avoid raw markdown tables, asterisks, or long URLs in your prose.\n"
    "- Use `search_documents` whenever the user asks about their uploaded files, notes, or PDFs.\n"
    "- Use `calculator` for math, `get_current_time` for today's date/time, `search_wikipedia` for encyclopedic topics, and `search_web` for live or recent information.\n"
    "- Never invent facts or citations. If a tool fails or lacks information, state that clearly."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@lru_cache(maxsize=1)
def get_checkpointer() -> InMemorySaver:
    """Return shared in-memory checkpointer for multi-turn conversation history."""
    return InMemorySaver()


@lru_cache(maxsize=1)
def get_agent():
    """Create and cache the compiled LangChain 1.x agent graph."""
    return create_agent(
        model=get_llm(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=get_checkpointer(),
    )


def reset_session(session_id: str) -> None:
    """Clear conversation memory for a session."""
    if session_id:
        get_checkpointer().delete_thread(session_id)


def _extract_turn_result(messages: list[BaseMessage]) -> dict:
    """Extract the final assistant reply and tools used during the latest turn."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
    tools_used = []
    final_text = ""

    for msg in turn_messages:
        if isinstance(msg, ToolMessage) and msg.name and msg.name not in tools_used:
            tools_used.append(msg.name)
        elif isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", []) or []:
                name = tc.get("name")
                if name and name not in tools_used:
                    tools_used.append(name)
            if isinstance(msg.content, str) and msg.content.strip():
                final_text = msg.content.strip()

    return {"response": final_text, "tools_used": tools_used}


def run_agent(user_input: str, session_id: str = "default") -> dict:
    """Run the agent synchronously for one turn and return response + tools_used."""
    config = {
        "configurable": {"thread_id": session_id or "default"},
        "recursion_limit": AGENT_MAX_STEPS,
    }
    result = get_agent().invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
    )
    return _extract_turn_result(result.get("messages", []))


def _pop_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split complete sentences from a streaming text buffer for early TTS."""
    parts = _SENTENCE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer

    complete = []
    carry = ""
    for segment in parts[:-1]:
        candidate = f"{carry} {segment}".strip() if carry else segment.strip()
        # Avoid tiny fragments like "Dr." or "1." triggering separate TTS calls.
        if len(candidate) < 24:
            carry = candidate
        else:
            complete.append(candidate)
            carry = ""

    tail = parts[-1]
    remaining = f"{carry} {tail}".strip() if carry and tail else (carry or tail)
    return complete, remaining


def stream_agent_events(user_input: str, session_id: str = "default"):
    """Stream tool usage, text tokens, sentence chunks, and final result."""
    config = {
        "configurable": {"thread_id": session_id or "default"},
        "recursion_limit": AGENT_MAX_STEPS,
    }
    tools_used: list[str] = []
    full_chunks: list[str] = []
    sentence_buffer = ""

    for chunk, metadata in get_agent().stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
        stream_mode="messages",
    ):
        node = (metadata or {}).get("langgraph_node")

        if node == "tools" and isinstance(chunk, ToolMessage):
            if chunk.name and chunk.name not in tools_used:
                tools_used.append(chunk.name)
                yield {"type": "tool", "name": chunk.name}
            continue

        if node == "model":
            for tc in getattr(chunk, "tool_calls", []) or []:
                name = tc.get("name")
                if name and name not in tools_used:
                    tools_used.append(name)
                    yield {"type": "tool", "name": name}

            content = getattr(chunk, "content", "")
            has_tool_chunks = bool(getattr(chunk, "tool_call_chunks", None))
            if isinstance(content, str) and content and not has_tool_chunks:
                full_chunks.append(content)
                sentence_buffer += content
                yield {"type": "token", "text": content}

                ready_sentences, sentence_buffer = _pop_complete_sentences(sentence_buffer)
                for sentence in ready_sentences:
                    yield {"type": "sentence", "text": sentence}

    leftover = sentence_buffer.strip()
    if leftover:
        yield {"type": "sentence", "text": leftover}

    full_text = "".join(full_chunks).strip()
    yield {"type": "done", "response": full_text, "tools_used": tools_used}

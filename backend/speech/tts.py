"""Text clean-up for speech. The audio itself is produced by the visitor's browser."""
import re

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_HEADER_RE = re.compile(r"^#{1,6}\s*", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_MULTI_WS_RE = re.compile(r"\s+")


def clean_text_for_speech(text: str) -> str:
    """Normalize Markdown and URLs into natural, speakable plain text."""
    if not text:
        return ""
    cleaned = _CODE_BLOCK_RE.sub(" (see code snippet in text) ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADER_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("*", "")
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned

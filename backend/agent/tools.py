from langchain_core.tools import tool
from backend.rag.retrieval import retrieve_documents_with_scores
from backend.rag.store import list_documents
from backend.tools.calculator import calculate
from backend.tools.datetime_tool import get_current_datetime
from backend.tools.pwa_actions import (
    close_app_pwa,
    find_contact_pwa,
    make_call_pwa,
    open_app_pwa,
    send_whatsapp_pwa,
)
from backend.tools.web_search import web_search
from backend.tools.wikipedia_tool import wikipedia_search


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic or math expressions such as (12+4)*3 or sqrt(144)."""
    try:
        return str(calculate(expression))
    except Exception as exc:
        return f"Calculation error: {exc}"


@tool
def search_documents(query: str) -> str:
    """Search the user's uploaded PDF, TXT, or MD documents for relevant facts and quotes."""
    if not list_documents():
        return "No documents are currently uploaded in the knowledge base."
    hits = retrieve_documents_with_scores(query)
    if not hits:
        return "No matching passages found in the uploaded documents for that query."
    parts = []
    for doc, score in hits:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[Source: {source}{page_label} | score: {score:.2f}]\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def search_web(query: str) -> str:
    """Search the public web for current news, events, weather, or up-to-date facts."""
    return web_search(query)


@tool
def search_wikipedia(query: str) -> str:
    """Look up established encyclopedic facts, biographies, history, or science on Wikipedia."""
    return wikipedia_search(query)


@tool
def get_current_time() -> str:
    """Get the current local date, day of week, and time."""
    return get_current_datetime()


@tool
def find_contact(query: str) -> str:
    """Search saved PWA contacts by name to get their phone number."""
    return find_contact_pwa(query)


@tool
def make_phone_call(contact_name: str = "", phone_number: str = "") -> str:
    """Open the phone dialer in the PWA for a contact name or phone number."""
    return make_call_pwa(contact_name=contact_name, phone_number=phone_number)


@tool
def send_whatsapp_message(message: str, contact_name: str = "", phone_number: str = "") -> str:
    """Open WhatsApp with a recipient contact/number and prefilled message."""
    return send_whatsapp_pwa(
        message=message,
        contact_name=contact_name,
        phone_number=phone_number,
    )


@tool
def open_app(app_name: str, query: str = "") -> str:
    """Open a supported app or web service (YouTube, Google Maps, WhatsApp, Spotify, Gmail, Calendar, Chrome, Instagram, Telegram, X)."""
    return open_app_pwa(app_name=app_name, query=query)


@tool
def close_app(app_name: str) -> str:
    """Close a browser tab opened by the PWA, or explain if it is an external OS app."""
    return close_app_pwa(app_name=app_name)


TOOLS = [
    calculator,
    search_documents,
    search_web,
    search_wikipedia,
    get_current_time,
    find_contact,
    make_phone_call,
    send_whatsapp_message,
    open_app,
    close_app,
]

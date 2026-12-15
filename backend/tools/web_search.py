from ddgs import DDGS


def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web via DuckDuckGo and return formatted results."""
    try:
        results = list(DDGS().text(query, max_results=max_results))
    except Exception as exc:
        return f"Search unavailable: {exc}"

    if not results:
        return "No web search results found."

    formatted = []
    for idx, item in enumerate(results, 1):
        title = item.get("title", "Untitled")
        body = item.get("body", "").strip()
        href = item.get("href", "")
        formatted.append(f"{idx}. {title}\n   {body}\n   URL: {href}")
    return "\n\n".join(formatted)

import wikipedia


def wikipedia_search(query: str) -> str:
    """Look up an encyclopedic topic on Wikipedia with disambiguation fallback."""
    try:
        page = wikipedia.page(query, auto_suggest=False)
        return f"Title: {page.title}\nURL: {page.url}\nSummary: {page.summary[:3000]}"
    except wikipedia.DisambiguationError as exc:
        if exc.options:
            try:
                page = wikipedia.page(exc.options[0], auto_suggest=False)
                others = ", ".join(exc.options[1:5])
                note = f"\nOther meanings: {others}" if others else ""
                return f"Title: {page.title}\nURL: {page.url}\nSummary: {page.summary[:2500]}{note}"
            except Exception:
                return f"Topic is ambiguous. Possible matches: {', '.join(exc.options[:6])}"
        return "Topic is ambiguous on Wikipedia."
    except wikipedia.PageError:
        candidates = wikipedia.search(query, results=5)
        if candidates:
            try:
                page = wikipedia.page(candidates[0], auto_suggest=False)
                return f"Title: {page.title}\nURL: {page.url}\nSummary: {page.summary[:3000]}"
            except Exception as exc:
                return f"Wikipedia lookup failed. Related topics: {', '.join(candidates)} ({exc})"
        return f"No Wikipedia page found for '{query}'."
    except Exception as exc:
        return f"Wikipedia unavailable: {exc}"

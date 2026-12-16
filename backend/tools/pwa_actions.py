from contextvars import ContextVar
import json
from urllib.parse import quote

from backend.contacts_store import find_matching_contacts, normalize_phone

_PWA_ACTIONS_CTX: ContextVar[list[dict] | None] = ContextVar("pwa_actions_ctx", default=None)

APP_DEEP_LINKS: dict[str, dict[str, str]] = {
    "youtube": {
        "name": "YouTube",
        "base": "https://www.youtube.com",
        "search": "https://www.youtube.com/results?search_query={q}",
    },
    "maps": {
        "name": "Google Maps",
        "base": "https://maps.google.com",
        "search": "https://maps.google.com/?q={q}",
    },
    "google maps": {
        "name": "Google Maps",
        "base": "https://maps.google.com",
        "search": "https://maps.google.com/?q={q}",
    },
    "whatsapp": {
        "name": "WhatsApp",
        "base": "https://wa.me/",
        "search": "https://wa.me/",
    },
    "spotify": {
        "name": "Spotify",
        "base": "https://open.spotify.com",
        "search": "https://open.spotify.com/search/{q}",
    },
    "gmail": {
        "name": "Gmail",
        "base": "https://mail.google.com",
        "search": "https://mail.google.com/mail/u/0/#search/{q}",
    },
    "calendar": {
        "name": "Google Calendar",
        "base": "https://calendar.google.com",
        "search": "https://calendar.google.com",
    },
    "google calendar": {
        "name": "Google Calendar",
        "base": "https://calendar.google.com",
        "search": "https://calendar.google.com",
    },
    "chrome": {
        "name": "Google Search",
        "base": "https://www.google.com",
        "search": "https://www.google.com/search?q={q}",
    },
    "google": {
        "name": "Google Search",
        "base": "https://www.google.com",
        "search": "https://www.google.com/search?q={q}",
    },
    "instagram": {
        "name": "Instagram",
        "base": "https://www.instagram.com",
        "search": "https://www.instagram.com",
    },
    "telegram": {
        "name": "Telegram",
        "base": "https://t.me",
        "search": "https://t.me",
    },
    "x": {
        "name": "X",
        "base": "https://x.com",
        "search": "https://x.com/search?q={q}",
    },
    "twitter": {
        "name": "X",
        "base": "https://x.com",
        "search": "https://x.com/search?q={q}",
    },
}


def init_pwa_action_queue() -> tuple[object, list[dict]]:
    queue: list[dict] = []
    token = _PWA_ACTIONS_CTX.set(queue)
    return token, queue


def reset_pwa_action_queue(token: object) -> None:
    try:
        _PWA_ACTIONS_CTX.reset(token)
    except ValueError:
        _PWA_ACTIONS_CTX.set(None)


def push_pwa_action(action_payload: dict) -> None:
    queue = _PWA_ACTIONS_CTX.get()
    if queue is not None:
        queue.append(action_payload)


def _resolve_number(contact_name: str, phone_number: str) -> tuple[str | None, str, str | None]:
    """Return (resolved_number, resolved_name, error_or_ambiguity_msg)."""
    cleaned_num = normalize_phone(phone_number)
    if cleaned_num and any(ch.isdigit() for ch in cleaned_num):
        return cleaned_num, contact_name.strip(), None

    q = (contact_name or "").strip()
    if not q:
        return None, "", "Please provide a contact name or phone number."

    matches = find_matching_contacts(q)
    if not matches:
        return (
            None,
            q,
            f"No contact named '{q}' found in your saved PWA contacts. "
            "Ask the user for their phone number or to add/import them in the Contacts drawer.",
        )

    exact = [m for m in matches if m.get("name", "").lower() == q.lower()]
    candidates = exact or matches
    unique_numbers = list(dict.fromkeys(m["phone_number"] for m in candidates))
    if len(unique_numbers) > 1:
        summary = json.dumps(
            [{"name": m["name"], "phone_number": m["phone_number"], "label": m.get("label", "")} for m in candidates],
            ensure_ascii=False,
        )
        return None, q, f"Multiple contacts matched '{q}'. Ask the user which one to use:\n{summary}"

    chosen = candidates[0]
    return chosen["phone_number"], chosen["name"], None


def find_contact_pwa(query: str) -> str:
    matches = find_matching_contacts(query)
    if not matches:
        return (
            f"No contact matching '{query}' found in saved PWA contacts. "
            "The user can add or import phone contacts using the Contacts button in the app."
        )
    return json.dumps(matches, ensure_ascii=False)


def make_call_pwa(contact_name: str = "", phone_number: str = "") -> str:
    resolved_num, resolved_name, err = _resolve_number(contact_name, phone_number)
    if err or not resolved_num:
        return err or "Could not resolve a phone number."

    label = f"Call {resolved_name}" if resolved_name else f"Call {resolved_num}"
    push_pwa_action(
        {
            "action": "MAKE_CALL",
            "url": f"tel:{resolved_num}",
            "label": label,
            "data": {"contact_name": resolved_name, "phone_number": resolved_num},
        }
    )
    target = f"{resolved_name} ({resolved_num})" if resolved_name else resolved_num
    return f"Triggered the phone dialer in the PWA for {target}."


def send_whatsapp_pwa(message: str, contact_name: str = "", phone_number: str = "") -> str:
    body = (message or "").strip()
    if not body:
        return "Message cannot be empty for WhatsApp."

    resolved_num, resolved_name, err = _resolve_number(contact_name, phone_number)
    if err or not resolved_num:
        return err or "Could not resolve a phone number."

    digits = "".join(ch for ch in resolved_num if ch.isdigit())
    if len(digits) < 7:
        return f"Phone number '{resolved_num}' is too short for WhatsApp."

    wa_url = f"https://wa.me/{digits}?text={quote(body)}"
    label = f"WhatsApp {resolved_name or digits}"
    push_pwa_action(
        {
            "action": "SEND_WHATSAPP",
            "url": wa_url,
            "label": label,
            "data": {"contact_name": resolved_name, "phone_number": digits, "message": body},
        }
    )
    target = resolved_name or digits
    return f"Opened WhatsApp for {target} with the message prefilled: \"{body}\"."


def open_app_pwa(app_name: str, query: str = "") -> str:
    cleaned = (app_name or "").strip()
    if not cleaned:
        return "Provide an application name to open."

    key = cleaned.lower()
    spec = APP_DEEP_LINKS.get(key)
    if spec is None:
        return (
            f"As a browser-based PWA, I can open supported web/app links "
            f"({', '.join(sorted({v['name'] for v in APP_DEEP_LINKS.values()}))}), "
            f"but cannot launch arbitrary local OS apps like '{cleaned}' directly."
        )

    q_clean = (query or "").strip()
    url = spec["search"].format(q=quote(q_clean)) if q_clean else spec["base"]
    push_pwa_action(
        {
            "action": "OPEN_APP",
            "url": url,
            "label": f"Open {spec['name']}",
            "data": {"app_name": spec["name"], "key": key, "query": q_clean},
        }
    )
    return f"Opened {spec['name']} in the browser/app."


def close_app_pwa(app_name: str) -> str:
    cleaned = (app_name or "").strip()
    key = cleaned.lower()
    push_pwa_action(
        {
            "action": "CLOSE_APP",
            "url": "",
            "label": f"Close {cleaned}",
            "data": {"app_name": cleaned, "key": key},
        }
    )
    return (
        f"Requested closing '{cleaned}'. Note: if it was opened in a browser tab by the PWA it will close; "
        "otherwise, browser PWAs cannot force-close external native OS apps—please close it from your device's recent apps."
    )

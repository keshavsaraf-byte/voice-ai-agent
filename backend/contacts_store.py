import json
from pathlib import Path
import re
import threading
from uuid import uuid4

from backend.config import ROOT_DIR

CONTACTS_FILE = ROOT_DIR / "data" / "contacts.json"
_LOCK = threading.RLock()


def normalize_phone(raw: str) -> str:
    """Keep digits and leading '+' for dialable phone numbers."""
    cleaned = re.sub(r"[^0-9+]", "", (raw or "").strip())
    if cleaned.count("+") > 1:
        cleaned = "+" + cleaned.replace("+", "")
    elif "+" in cleaned and not cleaned.startswith("+"):
        cleaned = cleaned.replace("+", "")
    return cleaned


def _read_store(path: Path | None = None) -> dict:
    target = path or CONTACTS_FILE
    if not target.exists():
        return {"contacts": []}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("contacts"), list):
            return data
    except Exception:
        pass
    return {"contacts": []}


def _write_store(data: dict, path: Path | None = None) -> None:
    target = path or CONTACTS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def list_contacts(path: Path | None = None) -> list[dict]:
    with _LOCK:
        return list(_read_store(path)["contacts"])


def upsert_contact(
    name: str,
    phone_number: str,
    label: str = "Mobile",
    path: Path | None = None,
) -> dict:
    cleaned_name = (name or "").strip()
    cleaned_phone = normalize_phone(phone_number)
    if not cleaned_name:
        raise ValueError("Contact name cannot be empty.")
    if not any(ch.isdigit() for ch in cleaned_phone):
        raise ValueError("Phone number must contain digits.")

    with _LOCK:
        store = _read_store(path)
        contacts = store["contacts"]
        for item in contacts:
            if (
                item.get("name", "").lower() == cleaned_name.lower()
                and normalize_phone(item.get("phone_number", "")) == cleaned_phone
            ):
                item["label"] = (label or "Mobile").strip() or "Mobile"
                _write_store(store, path)
                return item

        entry = {
            "id": uuid4().hex[:10],
            "name": cleaned_name,
            "phone_number": cleaned_phone,
            "label": (label or "Mobile").strip() or "Mobile",
        }
        contacts.append(entry)
        contacts.sort(key=lambda c: c.get("name", "").lower())
        _write_store(store, path)
        return entry


def import_contacts(items: list[dict], path: Path | None = None) -> int:
    added = 0
    for item in items:
        name = (item.get("name") or "").strip()
        phone = (item.get("phone_number") or "").strip()
        label = (item.get("label") or "Mobile").strip() or "Mobile"
        if not name or not phone:
            continue
        try:
            upsert_contact(name=name, phone_number=phone, label=label, path=path)
            added += 1
        except ValueError:
            continue
    return added


def delete_contact(contact_id: str, path: Path | None = None) -> bool:
    with _LOCK:
        store = _read_store(path)
        before = len(store["contacts"])
        store["contacts"] = [c for c in store["contacts"] if c.get("id") != contact_id]
        if len(store["contacts"]) == before:
            return False
        _write_store(store, path)
        return True


def find_matching_contacts(query: str, path: Path | None = None) -> list[dict]:
    q = (query or "").strip().lower()
    if not q:
        return []
    with _LOCK:
        contacts = _read_store(path)["contacts"]
        return [c for c in contacts if q in c.get("name", "").lower()]

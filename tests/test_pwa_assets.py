from fastapi.testclient import TestClient

from backend import contacts_store
from backend.agent import tools as agent_tools
from backend.main import app
from backend.tools.pwa_actions import init_pwa_action_queue, reset_pwa_action_queue


client = TestClient(app)


def test_pwa_manifest_and_assets_served():
    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    data = manifest_resp.json()
    assert data["short_name"] == "VoiceAgent"
    assert data["display"] == "standalone"
    assert len(data["icons"]) >= 2

    sw_resp = client.get("/sw.js")
    assert sw_resp.status_code == 200
    assert "CACHE_NAME" in sw_resp.text

    icon_192 = client.get("/icons/icon-192.png")
    icon_512 = client.get("/icons/icon-512.png")
    assert icon_192.status_code == 200
    assert icon_512.status_code == 200
    assert icon_192.content.startswith(b"\x89PNG")
    assert icon_512.content.startswith(b"\x89PNG")


def test_contacts_crud_and_pwa_call_whatsapp_open_close_tools(tmp_path, monkeypatch):
    contacts_file = tmp_path / "contacts.json"
    monkeypatch.setattr(contacts_store, "CONTACTS_FILE", contacts_file)

    add_resp = client.post(
        "/api/contacts",
        json={"name": "Rahul", "phone_number": "+91 98765 43210", "label": "Mobile"},
    )
    assert add_resp.status_code == 200
    cid = add_resp.json()["contact"]["id"]

    list_resp = client.get("/api/contacts")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["contacts"]) == 1

    tok, queue = init_pwa_action_queue()
    try:
        call_msg = agent_tools.make_phone_call.invoke({"contact_name": "Rahul"})
        assert "Triggered the phone dialer" in call_msg

        wa_msg = agent_tools.send_whatsapp_message.invoke(
            {"contact_name": "Rahul", "message": "I will reach in 10 minutes"}
        )
        assert "Opened WhatsApp for Rahul" in wa_msg

        open_msg = agent_tools.open_app.invoke({"app_name": "YouTube"})
        assert "Opened YouTube" in open_msg

        close_msg = agent_tools.close_app.invoke({"app_name": "YouTube"})
        assert "Requested closing" in close_msg
    finally:
        reset_pwa_action_queue(tok)

    assert [a["action"] for a in queue] == [
        "MAKE_CALL",
        "SEND_WHATSAPP",
        "OPEN_APP",
        "CLOSE_APP",
    ]
    assert queue[0]["url"] == "tel:+919876543210"
    assert queue[1]["url"].startswith("https://wa.me/919876543210?text=")
    assert queue[2]["url"] == "https://www.youtube.com"

    del_resp = client.delete(f"/api/contacts/{cid}")
    assert del_resp.status_code == 200

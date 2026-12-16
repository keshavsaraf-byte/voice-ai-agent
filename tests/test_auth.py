from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.auth import PasswordMiddleware


def _client() -> TestClient:
    app = FastAPI()
    app.add_middleware(PasswordMiddleware, password="example-pass")

    @app.get("/page")
    def page():
        return {"ok": True}

    @app.post("/action")
    def action():
        return {"ok": True}

    return TestClient(app)


def test_requests_without_the_password_are_rejected():
    client = _client()
    resp = client.get("/page")
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"].startswith("Basic")
    assert client.get("/page", auth=("me", "wrong")).status_code == 401
    assert client.post("/action").status_code == 401
    assert client.get("/page", headers={"Authorization": "Basic not-base64"}).status_code == 401


def test_the_password_grants_access_with_any_user_name():
    client = _client()
    assert client.get("/page", auth=("anyone", "example-pass")).status_code == 200
    assert client.post("/action", auth=("", "example-pass")).status_code == 200


def test_other_websites_cannot_make_changes_with_the_saved_password():
    resp = _client().post(
        "/action", auth=("me", "example-pass"), headers={"Sec-Fetch-Site": "cross-site"}
    )
    assert resp.status_code == 403

"""Optional shared-password protection (HTTP Basic) for deployments reachable from the internet."""

import base64
import secrets


class PasswordMiddleware:
    """Require a password on every request. Any user name is accepted.

    Written as plain ASGI so streaming responses pass through untouched. The browser shows its own
    sign-in prompt and then sends the password with every same-origin request. Use it only behind
    HTTPS (a tunnel or a hosting provider), since Basic auth is not encrypted by itself.
    """

    def __init__(self, app, password: str):
        self.app = app
        self.password = password.encode()

    def _authorized(self, headers: dict[bytes, bytes]) -> bool:
        scheme, _, encoded = headers.get(b"authorization", b"").partition(b" ")
        if scheme.lower() != b"basic":
            return False
        try:
            _user, _, supplied = base64.b64decode(encoded).partition(b":")
        except ValueError:
            return False
        return secrets.compare_digest(supplied, self.password)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = dict(scope["headers"])
        if not self._authorized(headers):
            return await self._reject(send, 401, b"Password required.")
        # The browser attaches the saved password automatically, so refuse changes that another
        # website tries to make on the signed-in user's behalf.
        if scope["method"] not in ("GET", "HEAD") and headers.get(b"sec-fetch-site") == b"cross-site":
            return await self._reject(send, 403, b"Cross-site request refused.")
        return await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send, status: int, message: bytes):
        response_headers = [(b"content-type", b"text/plain; charset=utf-8")]
        if status == 401:
            response_headers.append((b"www-authenticate", b'Basic realm="Voice AI Agent", charset="UTF-8"'))
        await send({"type": "http.response.start", "status": status, "headers": response_headers})
        await send({"type": "http.response.body", "body": message})

"""Local Sign in with ChatGPT OAuth support for the Codex provider.

The desktop app owns the loopback callback. Credentials are kept in a private
0600 file so the embedded Python runtime can refresh them without putting a
refresh token in the model configuration or in process arguments.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx

from ..config import _default_user_data_dir


AUTHORIZATION_ENDPOINT = "https://auth.openai.com/api/accounts/authorize"
TOKEN_ENDPOINT = "https://auth.openai.com/api/accounts/oauth/token"
ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode_b64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _pkce() -> tuple[str, str]:
    verifier = _b64(secrets.token_bytes(32))
    challenge = _b64(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def _safe_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _verify_rs256(token: str, jwks: dict[str, Any]) -> dict[str, Any]:
    """Verify the ID token with the JWKS using only Python's standard library."""
    pieces = token.split(".")
    if len(pieces) != 3:
        raise ValueError("invalid id_token")
    header = json.loads(_decode_b64(pieces[0]))
    claims = json.loads(_decode_b64(pieces[1]))
    if header.get("alg") != "RS256":
        raise ValueError("unsupported id_token algorithm")
    kid = header.get("kid")
    jwk = next((x for x in jwks.get("keys", []) if x.get("kid") == kid), None)
    if not isinstance(jwk, dict) or jwk.get("kty") != "RSA":
        raise ValueError("id_token key not found")
    n = int.from_bytes(_decode_b64(jwk["n"]), "big")
    e = int.from_bytes(_decode_b64(jwk["e"]), "big")
    sig = int.from_bytes(_decode_b64(pieces[2]), "big")
    size = (n.bit_length() + 7) // 8
    decoded = pow(sig, e, n).to_bytes(size, "big")
    digest = hashlib.sha256((pieces[0] + "." + pieces[1]).encode("ascii")).digest()
    digest_info = bytes.fromhex("3031300d060960864801650304020105000420") + digest
    expected = b"\x00\x01" + b"\xff" * (size - len(digest_info) - 3) + b"\x00" + digest_info
    if not secrets.compare_digest(decoded, expected):
        raise ValueError("id_token signature invalid")
    return claims


class _CallbackHandler(BaseHTTPRequestHandler):
    server: "_CallbackServer"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/auth/callback":
            self.send_error(404)
            return
        self.server.result = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        body = "<html><body><h2>MiniSkydive 授权完成</h2><p>可以返回应用继续使用。</p></body></html>"
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.server.event.set()

    def log_message(self, *_args: Any) -> None:
        return


class _CallbackServer(HTTPServer):
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _CallbackHandler)
        self.timeout = 1.0
        self.event = threading.Event()
        self.result: dict[str, str] | None = None


class ChatGPTOAuthStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (_default_user_data_dir() / "chatgpt-oauth.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pending: dict[str, Any] | None = None
        self._callback_thread: threading.Thread | None = None

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    def clear(self) -> None:
        with self._lock:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def _read(self) -> dict[str, Any]:
        with self._lock:
            return _safe_json(self.path)

    def status(self) -> dict[str, Any]:
        data = self._read()
        exp = float(data.get("expires_at", 0) or 0)
        return {
            "connected": bool(data.get("refresh_token") or (data.get("access_token") and exp > time.time())),
            "email": str(data.get("email") or ""),
            "subject": str(data.get("subject") or ""),
            "scopes": data.get("scope", "").split() if isinstance(data.get("scope"), str) else [],
            "expires_at": exp or None,
            "model": str(data.get("model") or "gpt-5.2-codex"),
        }

    def access_token(self) -> str | None:
        with self._lock:
            data = self._read()
            if not data.get("refresh_token") and not data.get("access_token"):
                return None
            if float(data.get("expires_at", 0) or 0) > time.time() + 60:
                return str(data["access_token"])
            refresh = data.get("refresh_token")
            if not refresh:
                return str(data.get("access_token") or "") or None
            try:
                updated = self._refresh(data)
                self._write(updated)
                return str(updated.get("access_token") or "") or None
            except Exception as exc:
                print(f"[OAuth] refresh failed: {type(exc).__name__}", flush=True)
                return None

    def _refresh(self, data: dict[str, Any]) -> dict[str, Any]:
        response = httpx.post(
            TOKEN_ENDPOINT,
            data={
                "grant_type": "refresh_token",
                "refresh_token": data["refresh_token"],
                "client_id": data.get("client_id") or DYNAMIC_CLIENT_ID,
                "resource": RESOURCE,
            },
            timeout=20,
        )
        response.raise_for_status()
        token = response.json()
        return {
            **data,
            "access_token": token["access_token"],
            "refresh_token": token.get("refresh_token") or data["refresh_token"],
            "id_token": token.get("id_token") or data.get("id_token", ""),
            "scope": token.get("scope") or data.get("scope", ""),
            "expires_at": time.time() + float(token.get("expires_in", 3600)),
        }

    def start(self, agent_name_hint: str = "MiniSkydive") -> str:
        with self._lock:
            if self._pending:
                return str(self._pending["url"])
            callback = _CallbackServer()
            verifier, challenge = _pkce()
            state = _b64(secrets.token_bytes(24))
            nonce = _b64(secrets.token_bytes(24))
            redirect = f"http://127.0.0.1:{callback.server_port}/auth/callback"
            saved = self._read()
            issued_client_id = str(saved.get("client_id") or "")
            client_id = issued_client_id or DYNAMIC_CLIENT_ID
            host_id = str(saved.get("ext_agent_host_id") or f"urn:uuid:{secrets.token_hex(16)}")
            params = {
                "client_id": client_id,
                "response_type": "code",
                "redirect_uri": redirect,
                "scope": SCOPES,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "nonce": nonce,
                "resource": RESOURCE,
                "ext_agent_host_id": host_id,
            }
            if issued_client_id:
                if saved.get("id_token"):
                    params["id_token_hint"] = str(saved["id_token"])
                if saved.get("email"):
                    params["login_hint"] = str(saved["email"])
            else:
                params["agent_name_hint"] = agent_name_hint
            url = AUTHORIZATION_ENDPOINT + "?" + urllib.parse.urlencode(params)
            self._pending = {"server": callback, "verifier": verifier, "state": state, "nonce": nonce, "redirect": redirect, "url": url, "client_id": client_id, "host_id": host_id, "dynamic": not bool(issued_client_id)}

            def wait_for_callback() -> None:
                try:
                    deadline = time.time() + 300
                    while not callback.event.is_set() and time.time() < deadline:
                        callback.handle_request()
                    result = callback.result
                    if result and result.get("code"):
                        self._finish(result)
                finally:
                    callback.server_close()
                    with self._lock:
                        self._pending = None

            self._callback_thread = threading.Thread(target=wait_for_callback, name="miniskydive-chatgpt-oauth", daemon=True)
            self._callback_thread.start()
            try:
                subprocess.Popen(["/usr/bin/open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                pass
            return url

    def _finish(self, result: dict[str, str]) -> None:
        with self._lock:
            pending = self._pending
            if not pending or not secrets.compare_digest(result.get("state", ""), pending["state"]):
                return
            if result.get("error"):
                print(f"[OAuth] authorization error: {result['error']}", flush=True)
                return
            supplied_client_id = result.get("client_id", "")
            if pending["dynamic"]:
                # New registration must return the issued client ID. Never save
                # dynamic_agent_client as a long-lived registration.
                if not supplied_client_id or supplied_client_id == DYNAMIC_CLIENT_ID:
                    raise ValueError("OAuth registration did not return an issued client_id")
                exchange_client_id = supplied_client_id
            else:
                if supplied_client_id and supplied_client_id != pending["client_id"]:
                    raise ValueError("OAuth callback client_id mismatch")
                exchange_client_id = pending["client_id"]
            response = httpx.post(
                TOKEN_ENDPOINT,
                data={
                    "grant_type": "authorization_code",
                    "client_id": exchange_client_id,
                    "code": result["code"],
                    "code_verifier": pending["verifier"],
                    "redirect_uri": pending["redirect"],
                    "resource": RESOURCE,
                },
                timeout=20,
            )
            response.raise_for_status()
            token = response.json()
            id_token = token.get("id_token", "")
            claims: dict[str, Any] = {}
            if id_token:
                jwks = httpx.get(f"{ISSUER}/.well-known/jwks.json", timeout=15).json()
                claims = _verify_rs256(id_token, jwks)
                audience = claims.get("aud")
                if claims.get("iss") != ISSUER or not (audience == exchange_client_id or (isinstance(audience, list) and exchange_client_id in audience)):
                    raise ValueError("id_token issuer or audience invalid")
                if claims.get("nonce") != pending["nonce"] or float(claims.get("exp", 0)) <= time.time():
                    raise ValueError("id_token nonce or expiry invalid")
            scope = token.get("scope") or SCOPES
            missing = {x for x in ("openid", "offline_access", "resource.invoke", "chatgpt.tokens.use.direct") if x not in str(scope).split()}
            if missing:
                raise ValueError("required OAuth scopes were not granted")
            self._write({
                "provider": "openai_chatgpt_plan",
                "client_id": exchange_client_id,
                "ext_agent_host_id": pending["host_id"],
                "access_token": token["access_token"],
                "refresh_token": token.get("refresh_token", ""),
                "id_token": id_token,
                "scope": scope,
                "expires_at": time.time() + float(token.get("expires_in", 3600)),
                "email": claims.get("email", ""),
                "subject": claims.get("sub", ""),
                "model": "gpt-5.2-codex",
            })


_STORE: ChatGPTOAuthStore | None = None


def get_chatgpt_oauth_store() -> ChatGPTOAuthStore:
    global _STORE
    if _STORE is None:
        _STORE = ChatGPTOAuthStore()
    return _STORE


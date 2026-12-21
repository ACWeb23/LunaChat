"""Access controls shared by LunaChat's UI and MCP transports."""
import base64
import logging
import os
import secrets
import threading
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi.responses import JSONResponse


LOCAL = {"localhost", "127.0.0.1", "::1"}


def install_access(api):
    token = os.getenv("LUNACHAT_MCP_TOKEN", "")
    password = os.getenv("LUNACHAT_PASSWORD", "")
    basic = base64.b64encode(f"luna:{password}".encode())

    @api.middleware("http")
    async def authorize(request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return JSONResponse({"detail": "Cross-origin request denied"}, 403)
        local = (request.client and request.client.host in LOCAL
                 and request.url.hostname in LOCAL)
        if not local and (not password or request.url.scheme != "https"):
            return JSONResponse({"detail": "LAN access requires HTTPS and a password"}, 403)
        auth = request.headers.get("authorization", "").encode()
        if request.url.path.rstrip("/") == "/mcp":
            if not token:
                return JSONResponse({"detail": "Set LUNACHAT_MCP_TOKEN to enable this endpoint"}, 503)
            if not secrets.compare_digest(auth, b"Bearer " + token.encode()):
                return JSONResponse({"detail": "MCP authentication required"}, 401,
                                    headers={"WWW-Authenticate": "Bearer"})
        elif password and not secrets.compare_digest(auth, b"Basic " + basic):
            return JSONResponse({"detail": "Sign in required"}, 401,
                                headers={"WWW-Authenticate": 'Basic realm="LunaChat"'})
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith(("/api/", "/mcp")):
            response.headers["Cache-Control"] = "no-store"
        return response


class Approvals:
    """Bounded, single-use approvals. Only a UI decision can release a call."""

    def __init__(self, timeout=90):
        self.timeout = timeout
        self.lock = threading.Lock()
        self.pending = {}

    def ask(self, server, tool, arguments, source):
        key = uuid.uuid4().hex
        event = threading.Event()
        display = dict(id=key, server=server, tool=tool, arguments=arguments, source=source)
        with self.lock:
            if len(self.pending) >= 4:
                return False
            self.pending[key] = (display, event)
        try:
            return event.wait(self.timeout) and display.get("allowed") is True
        finally:
            with self.lock:
                self.pending.pop(key, None)

    def list(self):
        with self.lock:
            return [item for item, _ in self.pending.values()]

    def decide(self, key, allow):
        with self.lock:
            item = self.pending.pop(key, None)
            if not item:
                return False
            display, event = item
            display["allowed"] = allow
            event.set()
            return True


_audit_lock = threading.Lock()


def audit(start, outcome):
    with _audit_lock:
        log = logging.Logger("lunachat.mcp", logging.INFO)
        Path("Data").mkdir(exist_ok=True)
        handler = RotatingFileHandler("Data/mcp.log", maxBytes=512_000, backupCount=3)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
        try:
            log.info("request=%s elapsed_ms=%d outcome=%s", uuid.uuid4().hex,
                     (time.monotonic() - start) * 1000, outcome)
        finally:
            handler.close()

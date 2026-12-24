"""A small Telegram Bot API client (standard library only).

The token is part of every request address, so no address ever goes into an error or a log line."""
from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
import uuid

log = logging.getLogger("propagon_bot")
UPDATES = ["message", "edited_message", "callback_query", "inline_query"]


class TelegramError(RuntimeError):
    """An error that Telegram answered; ``code`` is 0 when no answer came."""

    def __init__(self, method, code, description):
        super().__init__(f"{method}: {code} {description}")
        self.code, self.description = code, description


def _multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    """``files``: field name -> (file name, bytes)."""
    edge = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (name, data) in files.items():
        safe = "".join(c for c in name if c.isalnum() or c in "._-") or "file"
        out.append(f'--{edge}\r\nContent-Disposition: form-data; name="{k}"; filename="{safe}"\r\n'
                   "Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
    out.append(f"--{edge}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={edge}"


class Telegram:
    """``call("sendMessage", chat_id=1, text="hi")`` and shortcuts for what the bot uses."""

    def __init__(self, token: str, server: str = "https://api.telegram.org"):
        if not token or ":" not in token:
            raise ValueError("TELEGRAM_BOT_TOKEN is missing or is not a token from @BotFather")
        self._token, self._server = token, server.rstrip("/")

    @property
    def webhook_secret(self) -> str:
        """Telegram repeats this in every webhook request; it follows from the token, so it needs no setting."""
        return hashlib.sha256(b"propagon-webhook:" + self._token.encode()).hexdigest()

    def call(self, method: str, files: dict | None = None, within: float = 30.0, tries: int = 4, **args):
        """Calls a method with ``args`` and returns its result. ``within``: seconds to wait for the answer."""
        args = {k: v for k, v in args.items() if v is not None}
        if files:
            body, kind = _multipart({k: v if isinstance(v, str) else json.dumps(v) for k, v in args.items()}, files)
        else:
            body, kind = json.dumps(args).encode(), "application/json"
        for attempt in range(tries):
            req = urllib.request.Request(f"{self._server}/bot{self._token}/{method}", data=body,
                                         headers={"Content-Type": kind, "User-Agent": "propagon-bot"})
            try:
                with urllib.request.urlopen(req, timeout=within) as r:
                    return json.load(r)["result"]
            except urllib.error.HTTPError as e:
                try:
                    a = json.loads(e.read())
                except ValueError:
                    a = {}
                code, why = e.code, a.get("description", "error")
                wait = a.get("parameters", {}).get("retry_after", 2 ** attempt)
                if code != 429 and code < 500:
                    raise TelegramError(method, code, why) from None
            except (OSError, ValueError) as e:
                # An answer may be lost after the message was sent. Only a refused connection is certainly safe to repeat.
                code, why, wait = 0, type(e).__name__, 2 ** attempt
                refused = isinstance(getattr(e, "reason", None), ConnectionRefusedError)
                if method.startswith("send") and not refused:
                    raise TelegramError(method, 0, why) from None
            if attempt + 1 == tries or wait > 60:
                raise TelegramError(method, code, why)
            time.sleep(wait)

    def download(self, file_id: str, limit: int) -> bytes:
        f = self.call("getFile", file_id=file_id)
        if f.get("file_size", 0) > limit:
            raise ValueError("the file is too large")
        try:
            with urllib.request.urlopen(f"{self._server}/file/bot{self._token}/{f['file_path']}", timeout=30) as r:
                data = r.read(limit + 1)
        except OSError as e:
            raise TelegramError("download", getattr(e, "code", 0), type(e).__name__) from None
        if len(data) > limit:
            raise ValueError("the file is too large")
        return data

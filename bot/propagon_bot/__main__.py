"""``python -m propagon_bot`` runs the bot, ``python -m propagon_bot announce EVENT.json`` posts a release to a channel.

``TELEGRAM_BOT_TOKEN`` is required. With ``PUBLIC_URL`` (or ``RENDER_EXTERNAL_URL``) Telegram calls the bot at that
address; without it the bot asks Telegram for messages, which works on any computer, also behind a router."""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The bot itself only looks up formulas. Without the compiler and SciPy it takes 60 MB less; the jobs still use both.
if __name__ == "__main__":
    sys.modules.setdefault("numba", None)
    sys.modules.setdefault("scipy", None)

from .app import Bot, news  # noqa: E402
from .telegram import UPDATES, Telegram, TelegramError  # noqa: E402

log = logging.getLogger("propagon_bot")
PATH = "/telegram"


def server(bot: Bot, port: int) -> ThreadingHTTPServer:
    """Answers Telegram's calls on ``/telegram`` and health checks on ``/``."""
    secret = bot.tg.webhook_secret

    class Handler(BaseHTTPRequestHandler):
        timeout = 20

        def _end(self, code, text=b""):
            self.send_response(code)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(text)

        def do_GET(self):
            self._end(200 if self.path in ("/", "/health") else 404, b"Propagon bot\n")

        do_HEAD = do_GET

        def do_POST(self):
            given = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if self.path != PATH or not hmac.compare_digest(given.encode(), secret.encode()):
                return self._end(403)
            size = self.headers.get("Content-Length", "")
            if not size.isdigit() or int(size) > 1_000_000:
                return self._end(413)
            try:
                update = json.loads(self.rfile.read(int(size)))
            except ValueError:
                return self._end(400)
            self._end(200)                                         # first the answer, then the work
            bot.submit(update)

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


def poll(bot: Bot, stop: threading.Event):
    bot.tg.call("deleteWebhook")
    after = None
    while not stop.is_set():
        try:
            for u in bot.tg.call("getUpdates", offset=after, timeout=30, within=50, allowed_updates=UPDATES):
                after = u["update_id"] + 1
                bot.submit(u)
        except TelegramError as e:
            log.warning("%s", e)
            if e.code in (401, 404):
                raise SystemExit("Telegram does not accept this token.") from None
            stop.wait(5)


def announce(event_file: str) -> int:
    """Posts the release of a GitHub event to ``TELEGRAM_CHANNEL``. Nothing happens for data releases."""
    with open(event_file, encoding="utf-8") as f:
        r = json.load(f)["release"]
    if not re.match(r"v\d", r["tag_name"]) or r.get("prerelease") or r.get("draft"):
        print(f"{r['tag_name']} is not a new version, nothing to announce")
        return 0
    Telegram(os.environ["TELEGRAM_BOT_TOKEN"]).call(
        "sendMessage", chat_id=os.environ["TELEGRAM_CHANNEL"], text=news(r), parse_mode="HTML",
        link_preview_options=dict(is_disabled=True))
    print(f"{r['tag_name']} announced")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if argv[:1] == ["announce"]:
        return announce(argv[1])
    tg = Telegram(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
                  os.environ.get("TELEGRAM_API_SERVER", "https://api.telegram.org"))
    os.environ.pop("TELEGRAM_BOT_TOKEN", None)                     # the simulations do not inherit it
    bot, stop = Bot(tg), threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    url = (os.environ.get("PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").rstrip("/")
    http = None
    if url or os.environ.get("PORT"):
        http = server(bot, int(os.environ.get("PORT", 8080)))
        threading.Thread(target=http.serve_forever, daemon=True).start()
    log.info("running as @%s", bot.hello())
    if url:
        tg.call("setWebhook", url=url + PATH, secret_token=tg.webhook_secret, allowed_updates=UPDATES, max_connections=20)
        while not stop.is_set():
            time.sleep(0.5)
    else:
        threading.Thread(target=_poll_or_stop, args=(bot, stop), daemon=True).start()
        stop.wait()
    if http:
        http.shutdown()
    bot.queue.close()
    return 0


def _poll_or_stop(bot, stop):
    try:
        poll(bot, stop)
    except SystemExit as e:
        log.error("%s", e)
    finally:
        stop.set()


if __name__ == "__main__":
    sys.exit(main())

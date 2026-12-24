"""The bot itself: what each kind of message does. It holds nothing on disk."""
from __future__ import annotations

import html
import json
import logging
import math
import os
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import limits, quick, texts
from .jobs import Job, Queue, Refused
from .search import Docs, link
from .telegram import Telegram, TelegramError
from .texts import head, key, page, stats

log = logging.getLogger("propagon_bot")
esc = html.escape
BAND_NAMES = [("3.5 GHz", "3.5"), ("7 GHz", "7"), ("28 GHz", "28"), ("140 GHz", "140")]
RELEASES = "https://api.github.com/repos/propagon/propagon/releases?per_page=15"
WELCOME = Path(__file__).parent / "look" / "welcome.jpg"
LIVE_EVERY = 4.0                     # seconds between two edits of a live message


def distance(a, b) -> tuple[float, float]:
    """Metres east and north from ``a`` to ``b`` (lat, lon), for places close to each other."""
    k = 111_320.0
    return (b[1] - a[1]) * k * math.cos(math.radians(a[0])), (b[0] - a[0]) * k


def cut(s: str, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1].rsplit(" ", 1)[0] + "…"


class Bot:
    def __init__(self, tg: Telegram, queue: Queue | None = None, docs: Docs | None = None):
        self.tg, self.queue, self.docs = tg, queue or Queue(), docs or Docs()
        self.name = ""
        self._talk = limits.Rate(limits.MESSAGES_PER_MINUTE, 60)
        self._pool = ThreadPoolExecutor(8)
        self._seen, self._live, self._lock = {}, {}, threading.Lock()
        self._news = (0.0, None)
        self._welcome = None                                       # Telegram's id of the welcome picture
        self._rng = random.Random()

    # ----------------------------------------------------------------- setup
    def hello(self):
        """Checks the token and tells Telegram the commands; called once at the start."""
        self.name = self.tg.call("getMe")["username"]
        for method, args in (("setMyCommands", dict(commands=[dict(command=c, description=d) for c, d in texts.COMMANDS])),
                             ("setMyShortDescription", dict(short_description=texts.ABOUT)),
                             ("setMyDescription", dict(description=texts.DESCRIPTION))):
            try:
                self.tg.call(method, **args)
            except TelegramError as e:                             # cosmetic: the bot works without them
                log.warning("%s", e)
        self._pool.submit(self.docs.refresh)
        return self.name

    def submit(self, update: dict):
        """Handles an update in the background. Telegram may deliver one twice; the second is dropped."""
        n = update.get("update_id")
        with self._lock:
            if n in self._seen:
                return
            self._seen[n] = True
            while len(self._seen) > 2000:
                self._seen.pop(next(iter(self._seen)))
        self._pool.submit(self.handle, update)

    def handle(self, update: dict):
        try:
            if "message" in update:
                self.message(update["message"])
            elif "edited_message" in update:
                m = update["edited_message"]
                if "location" in m:
                    self.moved(m)
            elif "callback_query" in update:
                self.button(update["callback_query"])
            elif "inline_query" in update:
                self.inline(update["inline_query"])
        except TelegramError as e:                                 # for example: the person blocked the bot
            log.warning("%s", e)
        except Exception:
            log.exception("update %s", update.get("update_id"))

    # ----------------------------------------------------------------- sending
    def say(self, to: dict | int, text: str, buttons=None, reply=True):
        chat = to if isinstance(to, int) else to["chat"]["id"]
        args = dict(chat_id=chat, text=text, parse_mode="HTML", link_preview_options=dict(is_disabled=True))
        if buttons:
            args["reply_markup"] = dict(inline_keyboard=buttons)
        if isinstance(to, dict):
            if to.get("is_topic_message"):
                args["message_thread_id"] = to.get("message_thread_id")
            if reply and to["chat"]["type"] != "private":
                args["reply_parameters"] = dict(message_id=to["message_id"], allow_sending_without_reply=True)
        return self.tg.call("sendMessage", **args)

    def edit(self, chat, message_id, text, buttons=None):
        try:
            self.tg.call("editMessageText", chat_id=chat, message_id=message_id, text=text, parse_mode="HTML",
                         link_preview_options=dict(is_disabled=True),
                         reply_markup=dict(inline_keyboard=buttons) if buttons else None)
        except TelegramError as e:
            if "not modified" not in e.description:
                raise

    # ----------------------------------------------------------------- jobs
    def job(self, m: dict, user: int, title: str, kind: str, args: dict, files=None, done=None, **note):
        """Queues a simulation and tells the person; the result replaces that message."""
        j = Job(user, m["chat"]["id"], title, kind, args, done or self.finished, files or {}, note=note)
        try:
            before = self.queue.add(j)
        except Refused as e:
            self.say(m, esc(str(e)))
            return None
        wait = f"{before} job{'s' * (before > 1)} before it" if before else "Running now"
        sent = self.say(m, f"{head(title)}\n{wait}. The result comes here.")
        j.note.update(message=m, status=sent["message_id"])
        return j

    def _clear(self, job: Job):
        """Removes the "running" message. A short job may finish before that message has been sent."""
        for _ in range(50):
            if "status" in job.note:
                break
            time.sleep(0.1)
        else:
            return
        try:
            self.tg.call("deleteMessage", chat_id=job.chat, message_id=job.note["status"])
        except TelegramError:
            pass

    def finished(self, job: Job, r: dict, folder: str):
        """Sends a result: the picture with the text, then the files."""
        self._clear(job)
        m = job.note.get("message") or dict(chat=dict(id=job.chat, type="private"))
        if "error" in r:
            self.say(m, f"{head(job.title)}\n{esc(r['error'])}")
            return None
        with open(os.path.join(folder, r["photo"]), "rb") as f:
            data = f.read()
        text, long = r["text"], len(re.sub(r"<[^>]+>", "", r["text"])) > 1000       # a caption has 1024 characters
        args = dict(chat_id=job.chat, caption=head(job.title) if long else text, parse_mode="HTML")
        if m.get("is_topic_message"):
            args["message_thread_id"] = m.get("message_thread_id")
        if m["chat"]["type"] != "private":
            args["reply_parameters"] = dict(message_id=m["message_id"], allow_sending_without_reply=True)
        if job.note.get("buttons"):
            args["reply_markup"] = dict(inline_keyboard=job.note["buttons"])
        sent = self.tg.call("sendPhoto", files=dict(photo=("propagon.png", data)), within=90, **args)
        if long:
            self.say(m, text, reply=False)
        for name in r.get("files", []):
            with open(os.path.join(folder, name), "rb") as f:
                self.tg.call("sendDocument", files=dict(document=(name, f.read())), within=180, chat_id=job.chat,
                             message_thread_id=args.get("message_thread_id"))
        return sent

    # ----------------------------------------------------------------- messages
    def message(self, m: dict):
        who, private = m.get("from") or {}, m["chat"]["type"] == "private"
        if who.get("is_bot") or "id" not in who:
            return
        text = (m.get("text") or "").strip()
        cmd = re.match(r"/(\w+)(?:@(\w+))?(?:\s+|$)", text)
        if cmd and cmd[2] and cmd[2].lower() != self.name.lower():
            return                                                 # a command for another bot of the group
        tagged = bool(self.name) and f"@{self.name}".lower() in (text + " " + (m.get("caption") or "")).lower()
        mine = (m.get("reply_to_message") or {}).get("from", {}).get("username", "").lower() == self.name.lower()
        if not (private or cmd or tagged or (mine and self.name)):
            return                                                 # in a group, only what is meant for the bot
        if not self._talk.allow(who["id"]):
            return
        if cmd:
            f = getattr(self, "do_" + cmd[1].lower(), None)
            if f:
                f(m, who["id"], text[cmd.end():].strip())
            elif private:
                self.say(m, "I do not know this command. /help lists what I can do.")
        elif "location" in m:
            self.pin(m, who["id"])
        elif "photo" in m or str((m.get("document") or {}).get("mime_type", "")).startswith("image/"):
            self.photo(m, who["id"])
        elif "document" in m:
            self.setup(m, who["id"])
        elif text:
            q = re.sub(rf"@{re.escape(self.name)}\b", "", text, flags=re.I).strip() if self.name else text
            self.ask_or_loss(m, q)
        elif private:
            self.say(m, "I understand locations, photos, setup files and questions. /help shows examples.")

    # commands ------------------------------------------------------------
    def do_start(self, m, user, rest):
        """The first screen of the website, with buttons. The picture is uploaded once, then Telegram has it."""
        args = dict(chat_id=m["chat"]["id"], caption=texts.START, parse_mode="HTML",
                    message_thread_id=m.get("message_thread_id") if m.get("is_topic_message") else None,
                    reply_markup=dict(inline_keyboard=texts.START_KEYS))
        if self._welcome:
            try:
                self.tg.call("sendPhoto", photo=self._welcome, **args)
                return
            except TelegramError as e:
                if e.code != 400:                                  # 400: Telegram no longer knows the picture
                    raise
        r = self.tg.call("sendPhoto", files=dict(photo=("propagon.jpg", WELCOME.read_bytes())), within=60, **args)
        if r.get("photo"):
            self._welcome = r["photo"][-1]["file_id"]

    def near(self, m):
        """How to send a place. Telegram allows the button that sends it only in private chats."""
        private = m["chat"]["type"] == "private"
        self.tg.call("sendMessage", chat_id=m["chat"]["id"], text=texts.NEAR if private else
                     f"{head('Coverage near you')}\nSend a location here as a reply to me, or open a private chat with "
                     f"@{esc(self.name)}.", parse_mode="HTML",
                     message_thread_id=m.get("message_thread_id") if m.get("is_topic_message") else None,
                     reply_markup=dict(keyboard=[[dict(text="SEND MY LOCATION", request_location=True)]],
                                       resize_keyboard=True, one_time_keyboard=True) if private else None)

    def do_help(self, m, user, rest):
        self.say(m, texts.HELP.replace("{name}", self.name))

    def do_privacy(self, m, user, rest):
        self.say(m, texts.PRIVACY)

    def do_job(self, m, user, rest):
        self.say(m, texts.JOB)
        self.tg.call("sendDocument", chat_id=m["chat"]["id"], files=dict(document=("setup.toml", texts.EXAMPLE.encode())),
                     reply_markup=dict(inline_keyboard=[[key("Run this example", "ex", main=True)]]),
                     message_thread_id=m.get("message_thread_id") if m.get("is_topic_message") else None)

    def do_jobs(self, m, user, rest):
        mine = self.queue.of(user)
        self.say(m, head("Your jobs") + "\n" + "\n".join(f"{esc(j.title)}: {j.state}" for j in mine) if mine
                 else "You have no jobs right now.")

    def do_cancel(self, m, user, rest):
        n = self.queue.cancel(user)
        self.say(m, f"Stopped {n} job{'s' * (n != 1)}." if n else "You have no jobs right now.")

    def _numbers(self, m, rest, example):
        try:
            q = quick.parse(rest)
        except ValueError as e:
            self.say(m, esc(str(e)))
            return None
        if q is None:
            self.say(m, f"Please give a scenario, the frequency in GHz and the distance in metres:\n<code>{example}</code>\n"
                        "Scenarios: UMa (city, high antenna), UMi (street), RMa (country), SMa (suburb), InH (office), "
                        "InF-DH (factory) and others.")
        return q

    def do_sim(self, m, user, rest):
        q = self._numbers(m, rest, "/sim umi 28 150")
        if q:
            self.run_sim(m, user, *q, seed=self._rng.randrange(1, 10000))

    def run_sim(self, m, user, sc, f, d, seed):
        again = [[key("Another draw", f"sim:{sc}:{f:g}:{d:g}")]]
        self.job(m, user, f"{sc} · {f:g} GHz · {d:g} m", "channel", dict(scenario=sc, ghz=f, metres=d, seed=seed),
                 buttons=again)

    def do_loss(self, m, user, rest):
        q = self._numbers(m, rest, "/loss uma 3.5 500")
        if q:
            self.say(m, quick.answer(*q))

    def do_ask(self, m, user, rest):
        if rest:
            self.ask_or_loss(m, rest)
        else:
            self.say(m, "Ask me something, for example:\n<code>/ask how do I simulate a moving user</code>")

    def do_city(self, m, user, rest):
        from propagon.atlas import library
        found = library.search(rest) if rest else []
        if not found:
            n = len(library.library_index()["scenarios"])
            self.say(m, f"The library has {n} ray-traced places, free to download. Give a city or a country, for example "
                        "<code>/city tokyo</code>" if not rest else f"No place matches “{esc(cut(rest, 60))}”. Try a country, or "
                        f"see all places on {link('atlas/')}")
            return
        lines = [f"<b>{esc(e['city'])}</b>, {esc(e['country'])}: <code>{esc(e['name'])}</code>, {e['n_buildings']} buildings, "
                 f"{e['bytes'] / 1e6:.0f} MB" for e in found[:8]]
        more = f"\nand {len(found) - 8} more on {link('atlas/')}" if len(found) > 8 else ""
        self.say(m, "\n".join(lines) + more + "\n\nLoad one in Python:\n<pre>from propagon import atlas\n"
                 f"city = atlas.load(\"{esc(found[0]['name'])}\")</pre>",
                 [[key(f"Coverage in {cut(e['city'], 24)}", f"pin:{e['lat']:.5f},{e['lon']:.5f}:3.5")]
                  for e in found[:3]])

    def do_release(self, m, user, rest):
        r = self.release()
        if r is None:
            self.say(m, f"I could not reach GitHub. All releases: {link('releases/')}")
            return
        self.say(m, news(r), [[page("Release notes", r["html_url"]), page("Docs", link("docs/"))]])

    def release(self):
        """The newest version on GitHub (data releases such as the city library are left out), kept for an hour."""
        t, r = self._news
        if r is None or time.monotonic() - t > 3600:
            try:
                q = urllib.request.Request(RELEASES, headers={"User-Agent": "propagon-bot"})
                with urllib.request.urlopen(q, timeout=20) as f:
                    r = next((x for x in json.load(f) if re.match(r"v\d", x["tag_name"]) and not x["prerelease"]), r)
                self._news = (time.monotonic(), r)
            except (OSError, ValueError) as e:
                log.warning("releases: %s", type(e).__name__)
        return r

    def do_quiz(self, m, user, rest):
        if rest.lower().startswith(("path", "pic")):
            self.job(m, user, "A quiz question with a picture", "quiz", dict(seed=self._rng.randrange(1, 10 ** 6)),
                     done=self.quiz_ready)
            return
        q = quick.quiz_question(self._rng)
        self._poll(m, q["question"], q["options"], q["correct"], q["why"])

    def _poll(self, m, question, options, correct, why):
        self.tg.call("sendPoll", chat_id=m["chat"]["id"], question=question, options=[dict(text=o) for o in options],
                     type="quiz", correct_option_ids=[correct], explanation=why, is_anonymous=False,
                     message_thread_id=m.get("message_thread_id") if m.get("is_topic_message") else None)

    def quiz_ready(self, job, r, folder):
        m, ok = job.note.get("message"), "error" not in r
        if ok:
            r["text"] = "Does this phone see the base station?"
        self.finished(job, r, folder)
        if ok and m:
            why = ("It does: one path carries " if r["los"] else "It does not: the strongest path carries only "
                   if r["share"] < 0.5 else "It does not, although one path carries ") + f"{100 * r['share']:.0f} % of the power."
            self._poll(m, "Does this phone see the base station?", ["Yes, direct sight", "No, only echoes"],
                       0 if r["los"] else 1, why + " Simulated with Propagon.")

    # questions ------------------------------------------------------------
    def ask_or_loss(self, m, q):
        try:
            n = quick.parse(q)
        except ValueError as e:
            self.say(m, esc(str(e)))
            return
        self.say(m, quick.answer(*n) if n else self.answer(q))

    def answer(self, q: str) -> str:
        found = self.docs.find(q)
        if not found:
            return ("I found nothing about that in the docs. Try other words, or ask people at "
                    "https://github.com/propagon/propagon/discussions")
        best = found[0]
        out = [f"<b><a href=\"{esc(link(best['u']))}\">{esc(cut(best['t'], 100))}</a></b>"]
        body = best.get("h") or best.get("w") or best.get("d")
        if body:
            out.append(esc(cut(body, 700)))
        tries = [x for x in best.get("l") or [] if len(x) == 3][:3]
        if tries:
            out.append("Try it: " + " · ".join(f"<a href=\"{esc(link(u))}\">{esc(cut(t.split(': ', 1)[-1], 60))}</a>"
                                               for _, t, u in tries))
        if len(found) > 1:
            out.append("See also: " + " · ".join(f"<a href=\"{esc(link(r['u']))}\">{esc(cut(r['t'], 60))}</a>"
                                                 for r in found[1:]))
        return "\n\n".join(out)

    # places ----------------------------------------------------------------
    def pin(self, m, user):
        at = m["location"]
        b = (at["latitude"], at["longitude"])
        if at.get("live_period"):
            self.live(m, user, b)
            return
        first = (m.get("reply_to_message") or {}).get("location")
        if first:
            a = (first["latitude"], first["longitude"])
            code = f"{a[0]:.5f},{a[1]:.5f},{b[0]:.5f},{b[1]:.5f}"
            self.say(m, head("Link between two places") + "\nFrom the first place (base station) to the second (phone). "
                     "At which frequency?", [[key(t, f"ln:{code}:{g}") for t, g in BAND_NAMES[k:k + 2]] for k in (0, 2)])
            return
        self.say(m, head("Coverage map") + "\nA base station at this place. Which frequency should I ray trace?\n\n"
                    "<i>For a single link, reply to your location with a second one.</i>",
                 [[key(t, f"pin:{b[0]:.5f},{b[1]:.5f}:{g}") for t, g in BAND_NAMES[k:k + 2]]
                  for k in (0, 2)])

    def live(self, m, user, at):
        """A live location: one coverage map, then the message follows the person on it."""
        key = (m["chat"]["id"], m["message_id"])
        until = time.time() + min(m["location"]["live_period"], 8 * 3600)
        with self._lock:
            self._live = {k: v for k, v in self._live.items() if v["until"] > time.time()}
            if len(self._live) >= 200:
                self._live.pop(next(iter(self._live)))
            self._live[key] = dict(until=until, grid=None, busy=True, last=0.0, user=user, at=at, message=m, show=None)
        if not self.job(m, user, "Map for your walk", "coverage", dict(lat=at[0], lon=at[1], ghz="3.5", live=True),
                        done=self.live_ready, live=key):
            self._live.pop(key, None)

    def live_ready(self, job, r, folder):
        s = self._live.get(job.note["live"])
        if s is None:
            self._clear(job)
            return
        s["busy"] = False
        self.finished(job, r, folder)
        if "error" in r:
            s["retry"] = time.time() + 120
            return
        s["grid"], s["show"] = r["grid"], None
        self.follow(s, s["at"], first=True)

    def moved(self, m):
        s = self._live.get((m["chat"]["id"], m["message_id"]))
        if s is None:
            return
        at = m["location"]
        s["at"] = (at["latitude"], at["longitude"])
        if not at.get("live_period"):                              # the person stopped sharing
            self._live.pop((m["chat"]["id"], m["message_id"]), None)
            return
        if s["busy"] or time.time() < s.get("retry", 0):
            return
        g = s["grid"]
        if g:
            x, y = distance((g["lat"], g["lon"]), s["at"])
        if not g or max(abs(x), abs(y)) > 0.92 * g["half"]:        # walked off the map: trace the next one
            s["busy"] = True
            if not self.job(m, s["user"], "Next map for your walk", "coverage",
                            dict(lat=s["at"][0], lon=s["at"][1], ghz="3.5", live=True), done=self.live_ready,
                            live=(m["chat"]["id"], m["message_id"])):
                s["busy"], s["retry"] = False, time.time() + 600
            return
        self.follow(s, s["at"])

    def follow(self, s, at, first=False):
        with self._lock:
            if not first and time.time() - s["last"] < LIVE_EVERY:
                return
            s["last"] = time.time()
        text = signal_text(s["grid"], at)
        if s["show"] is None:
            s["show"] = self.say(s["message"], text, reply=False)["message_id"]
        else:
            self.edit(s["message"]["chat"]["id"], s["show"], text)

    # files -----------------------------------------------------------------
    def _fetch(self, m, file_id, limit):
        try:
            return self.tg.download(file_id, limit)
        except ValueError:
            self.say(m, f"This file is too large. Up to {limit // 1000} kB work here.")
        return None

    def photo(self, m, user):
        if "photo" in m:
            sizes = sorted(m["photo"], key=lambda p: p["width"])
            file = next((p for p in sizes if p["width"] >= 320), sizes[-1])["file_id"]
        else:
            file = m["document"]["file_id"]
        data = self._fetch(m, file, 8_000_000)
        if data:
            self.job(m, user, "Your photo over a 5G link", "photo", {}, files={"photo.in": data})

    def setup(self, m, user):
        name = str(m["document"].get("file_name", ""))
        if not name.lower().endswith((".toml", ".json", ".txt")):
            self.say(m, "I run setup files in TOML or JSON. /job sends you an example.")
            return
        data = self._fetch(m, m["document"]["file_id"], 200_000)
        if data is None:
            return
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            self.say(m, "This is not a text file. /job sends you an example.")
            return
        self.job(m, user, cut(name, 60), "setup", dict(text=text))

    # buttons and inline ----------------------------------------------------
    def button(self, q):
        user, m, data = q["from"]["id"], q.get("message"), str(q.get("data", ""))
        self.tg.call("answerCallbackQuery", callback_query_id=q["id"])
        if not m or "chat" not in m or not self._talk.allow(user):
            return
        kind, _, rest = data.partition(":")
        bands = {g for _, g in BAND_NAMES}
        try:
            if kind == "ex":
                self.job(m, user, "setup.toml", "setup", dict(text=texts.EXAMPLE))
            elif kind == "go" and rest in ("near", "job", "quiz", "help"):
                self.near(m) if rest == "near" else getattr(self, "do_" + rest)(m, user, "")
            elif kind == "sim":
                sc, f, d = rest.split(":")
                p = quick.parse(f"{sc} {f} {d}")
                if p:
                    self.run_sim(m, user, *p, seed=self._rng.randrange(1, 10000))
            elif kind in ("pin", "ln"):
                place, g = rest.rsplit(":", 1)
                v = [float(x) for x in place.split(",")]
                if g not in bands or len(v) != (2 if kind == "pin" else 4) or not all(map(math.isfinite, v)):
                    return
                if kind == "pin":
                    other = [[key(t, f"pin:{place}:{k}") for t, k in BAND_NAMES if k != g]]
                    self.job(m, user, f"Coverage · {g} GHz", "coverage", dict(lat=v[0], lon=v[1], ghz=g), buttons=other)
                else:
                    other = [[key(t, f"ln:{place}:{k}") for t, k in BAND_NAMES if k != g]]
                    self.job(m, user, f"Link · {g} GHz", "link", dict(a=v[:2], b=v[2:], ghz=g), buttons=other)
        except ValueError:
            log.warning("button with unexpected data")

    def inline(self, q):
        if not self._talk.allow(q["from"]["id"]):
            return
        text, out = q.get("query", "").strip(), []

        def item(title, about, body):
            out.append(dict(type="article", id=str(len(out)), title=cut(title, 60), description=cut(about, 110),
                            input_message_content=dict(message_text=body, parse_mode="HTML",
                                                       link_preview_options=dict(is_disabled=True))))
        try:
            n = quick.parse(text) if text else ("UMi", 28.0, 150.0)
            if n:
                r = quick.path_loss(*n)
                item(f"{n[0]}, {n[1]:g} GHz, {n[2]:g} m",
                     f"{r['los']:.0f} dB with direct sight, {r['nlos']:.0f} dB without", quick.answer(*n))
        except ValueError as e:
            item("Out of range", str(e), esc(str(e)))
        if not out:
            for r in self.docs.find(text, 6):
                about = cut(r.get("w") or r.get("d") or r.get("h"), 300)
                item(r["t"], about or r["s"] or "", f"<b><a href=\"{esc(link(r['u']))}\">{esc(cut(r['t'], 100))}</a></b>\n{esc(about)}")
        self.tg.call("answerInlineQuery", inline_query_id=q["id"], results=out, cache_time=300)


def signal_text(g: dict, at) -> str:
    """The signal at a place on the grid of a coverage result."""
    x, y = distance((g["lat"], g["lon"]), at)
    n, step = len(g["rx"]), 2 * g["half"] / (len(g["rx"]) - 1)
    best = None
    for i in range(n):                                             # nearest outdoor point: GPS often lands inside walls
        for j in range(n):
            if g["rx"][i][j] < 900:
                d = math.hypot(-g["half"] + j * step - x, -g["half"] + i * step - y)
                if best is None or d < best[0]:
                    best = (d, i, j)
    top = head(f"Your signal · {g['ghz']} GHz") + "\n"
    if best is None or best[0] > 25:
        return top + "You are inside a building or off the map. The map shows streets and open ground."
    _, i, j = best
    rx, away = g["rx"][i][j], math.hypot(x - g["mast"][0], y - g["mast"][1])
    bars = sum(rx >= t for t in (-110, -100, -90, -80, -70))
    if rx <= -190:
        return top + f"No signal here: buildings block every path.\nThe simulated antenna is {away:.0f} m away."
    mbit = g["rate"][i][j]
    rate = f"{mbit / 1000:.1f} Gbit/s" if mbit >= 1000 else f"{mbit:.0f} Mbit/s"
    return (top + stats(("▰" * bars + "▱" * (5 - bars), f"{rx:.0f} dBm"), (rate, "alone in the cell"),
                        (f"{away:.0f} m", "to the antenna, " + ("in direct sight" if g["los"][i][j] else "hidden by buildings")))
            + f"\n<i>Simulated antenna {esc(g['where'])}. Updates as you walk.</i>")


def news(r: dict) -> str:
    """A release as a message."""
    title = r.get("name") or r["tag_name"]
    body = re.sub(r"[#*`]|\[([^\]]*)\]\([^)]*\)", lambda x: x[1] or "", r.get("body") or "")
    body = "\n".join(re.sub(r"^\s*-\s+", "• ", s).rstrip() for s in body.splitlines())
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) > 900:
        body = body[:900].rsplit("\n", 1)[0].rstrip() + "\n…"
    v = r["tag_name"].lstrip("v")
    return (f"{head(title)}\n\n{esc(body)}\n\n<pre>pip install --upgrade propagon=={esc(v)}</pre>\n"
            f"<a href=\"{esc(r['html_url'])}\">Release notes</a> · <a href=\"{link('docs/')}\">Docs</a>")

"""What the bot says: short, calm and without emoji, like the website. Plain words, and Telegram's HTML tags."""
import html
import re


def caps(s: str) -> str:
    """Capitals for a headline. Units and names such as GHz, UMi or InF-DH keep their case."""
    return " ".join(w if w == "m" or re.search(r"[a-z][A-Z]|[A-Z][A-Z]+[a-z]", w) else w.upper() for w in s.split(" "))


def head(s: str) -> str:
    """The headline of a message."""
    return f"<b>{html.escape(caps(s))}</b>"


def stats(*rows) -> str:
    """Results as the website shows them: the number first, then what it means."""
    return "<blockquote>" + "\n".join(f"<b>{html.escape(re.sub('^-', '−', n))}</b>  {html.escape(t)}" for n, t in rows) + "</blockquote>"


def key(text: str, data: str, main=False) -> dict:
    """A button in capitals; ``main`` makes it blue."""
    return dict(text=caps(text), callback_data=data, **(dict(style="primary") if main else {}))


def page(text: str, url: str) -> dict:
    return dict(text=caps(text), url=url)


SITE = "https://propagon.github.io/"
START = """Send a <b>location</b> and see 5G and 6G coverage there, ray traced through the real buildings. Send a <b>photo</b> and get it back over a 5G link. Or just <b>ask</b>.

<i>Powered by JuliaSpace LLC</i>"""
CHICAGO = "41.8685,-87.6244"
START_KEYS = [[key("Coverage near me", "go:near", main=True)],
              [key("See an example", f"pin:{CHICAGO}:3.5"), key("Simulate", "sim:UMi:28:150")],
              [key("Run a job", "go:job"), key("Radio quiz", "go:quiz")],
              [key("All features", "go:help"), page("Website", SITE)]]

NEAR = f"""{head("Coverage near you")}
Tap the button below the message field, or tap the paper clip and choose <b>Location</b>. The clip also lets you pick any other place on the map.

Then choose a frequency. The map takes about a minute.

<i>The map server gets the place rounded to about 100 m, and nothing about you.</i>"""

HELP = f"""{head("Your place")}
<b>Location</b>: the coverage of an antenna there
<b>Second location</b>, as a reply to the first: the link between the two
<b>Live location</b>: your signal while you walk

{head("Simulate")}
/sim umi 28 150: a 3GPP channel (scenario, GHz, metres)
/loss uma 3.5 500: only the path loss, at once
/job: send a setup file, get the results
/jobs: what is running, /cancel: stop it
<b>Photo</b>: how it looks after a 5G link

{head("Learn")}
/ask how do I add a RIS: the guide, with links
/city tokyo: places of the free city library
/quiz: a question, /quiz path: one with a picture
/release: the newest version

{head("In any chat")}
Type <code>@{{name}} umi 28 150</code> and pick the answer.

/privacy: what happens to your data"""

JOB = f"""{head("Send a job")}
Send me a file such as <code>setup.toml</code>. It is the same format as <code>propagon run setup.toml</code>. You get a picture and all results as a zip, in this chat, when it is done.

This example runs as it is. Change the location to your own street:"""

EXAMPLE = """# Propagon job: signal of a street antenna around a real place
[simulation]
model = "coverage"       # or "3gpp", "raytrace", "hybrid", "tcsl"
scenario = "UMi"
fc = 3.5e9               # Hz
bandwidth = 100e6
seed = 1

[scene]
location = [41.8685, -87.6244]   # latitude, longitude: the buildings come from OpenStreetMap
radius_m = 200
# or a made-up city:  city_grid = { n_x = 3, n_y = 3, block = 60, street = 20 }

[[transmitters]]
position = [30.0, 0.0, 10.0]     # metres east, north and up from the location
power_dbm = 50

[receivers]
grid = { x = [-200, 200, 41], y = [-200, 200, 41], z = 1.5 }
# or single places:   positions = [[40, 80, 1.5], [0, -40, 1.5]]

[output]
formats = ["json", "npz"]        # also "csv" and "ns3-qd"
"""

PRIVACY = f"""{head("Privacy")}
• The bot keeps no database. Your messages, places and photos stay in memory while a job runs or while a live location is on, and its files are deleted right after.
• For a location, it asks a public map server (OpenFreeMap, or Overpass) for the buildings around it, with the place rounded to about 100 m and nothing about you. That map stays in a cache.
• To keep the bot usable for everybody, it counts how many jobs an account sent in the last hour.
• Telegram itself sees everything you send to a bot. See telegram.org/privacy

Questions: github.com/propagon/propagon/discussions"""

COMMANDS = [("sim", "Simulate a 3GPP channel: /sim umi 28 150"), ("loss", "Path loss at once: /loss uma 3.5 500"),
            ("job", "Send a setup file as a job"), ("jobs", "Your jobs"), ("cancel", "Stop your jobs"),
            ("ask", "Ask about Propagon"), ("city", "Find a place in the city library"),
            ("quiz", "A radio question"), ("release", "The newest version"), ("help", "Everything the bot can do"),
            ("privacy", "What happens to your data")]
ABOUT = "6G channel simulations in Telegram: coverage at your location, jobs, answers. Powered by JuliaSpace LLC."
DESCRIPTION = ("Propagon simulates 6G radio channels. Send a location to see the coverage of an antenna there, ray traced "
               "through the real buildings. Send a photo to see it after a 5G link, or a setup file to run a job. "
               "Free and open source, powered by JuliaSpace LLC.")

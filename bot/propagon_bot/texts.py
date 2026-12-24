"""What the bot says. Plain words, and Telegram's HTML tags."""

START = """<b>Propagon</b> simulates 6G radio channels. Here you can use it without a computer:

📍 Send a <b>location</b>: see the 5G or 6G coverage of an antenna there, ray traced through the real buildings
🚶 Share your <b>live location</b>: the message shows your signal as you walk
📡 Reply to a location with a <b>second location</b>: get the radio link between them
🖼 Send a <b>photo</b>: get it back as it looks after a 5G link
📄 Send a <b>setup file</b> (.toml): it runs as a job and you get the results
❓ Ask a <b>question</b> about Propagon

/sim umi 28 150 simulates a 3GPP channel
/quiz asks a radio question, good for groups
/help lists everything

Powered by JuliaSpace LLC"""

HELP = """<b>Simulate</b>
/sim umi 28 150: a 3GPP channel (scenario, GHz, metres)
/loss uma 3.5 500: only the path loss, at once
/job: how to send a setup file as a job
/jobs: your jobs, /cancel: stop them

<b>Your place</b>
Tap 📎, then Location. After a pin you choose the frequency. Reply to a pin with another pin for the link between the two. Share your live location to see the signal while you walk.

<b>Learn</b>
/ask how do I add a RIS: finds the guide, with the code
/city tokyo: places of the free city library
/quiz: a question, /quiz path: one with a picture
/release: the newest version

<b>In any chat</b>
Type @{name} umi 28 150 and pick the answer.

/privacy: what happens to your data"""

JOB = """<b>Send a job</b>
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

PRIVACY = """<b>Privacy</b>
• The bot keeps no database. Your messages, places and photos stay in memory while a job runs or while a live location is on, and its files are deleted right after.
• For a location, it asks a public OpenStreetMap server for the buildings around it, with the place rounded to about 100 m and nothing about you. That map stays in a cache.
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

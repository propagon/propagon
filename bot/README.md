# Propagon in Telegram

A Telegram bot that runs Propagon simulations for anyone, from a phone, without installing anything.
Powered by JuliaSpace LLC.

| Send | Get |
|---|---|
| A location | The coverage of a base station there at 3.5, 7, 28 or 140 GHz, ray traced through the buildings of OpenStreetMap (map tiles of OpenFreeMap, or an Overpass server when those fail) |
| A location as reply to another one | The radio link between the two: paths on the map, path loss, rate, delay spread, `paths.csv` |
| A live location | One message that follows you and shows the signal where you stand |
| A photo | The photo after a 5G link at three signal levels (LDPC, 16QAM, fading) |
| A setup file (`.toml`, `.json`) | A job: the same format as `propagon run setup.toml`, answered with a picture and a zip of the results |
| `/sim umi 28 150` | A 3GPP channel with its Python code and `channel.npz` |
| `/loss uma 3.5 500` | Path loss at once |
| `/quiz`, `/quiz path` | A quiz question, computed by the simulator |
| `/ask ...` or any question | The matching page of the docs with links to demos and examples |
| `/city tokyo`, `/release` | The city library, the newest version |
| `@YourBot umi 28 150` in any chat | Path loss as a message in that chat |

## Create the bot (5 minutes, on a phone)

1. In Telegram, open [@BotFather](https://t.me/BotFather) and send `/newbot`. Choose a name (Propagon) and a username that ends in `bot`.
2. Send `/setinline` to BotFather, choose the bot, and give a hint such as `umi 28 150`. This allows its use inside other chats.
3. BotFather answers with a token. Whoever has it controls the bot. Put it only into the settings of the hosting
   service (variable `TELEGRAM_BOT_TOKEN`), never into a chat, an issue or this repository. `/revoke` makes a new one.

The bot sets its commands and description by itself when it starts.

## Run it

```bash
docker build -f bot/Dockerfile -t propagon-bot .          # in the root of the repository
docker run -d --restart unless-stopped -e TELEGRAM_BOT_TOKEN --memory 3g propagon-bot
```

Or without Docker: `pip install -e ".[fast]" -r bot/requirements.txt`, then `cd bot && python -m propagon_bot`.

A machine with 2 processors and 4 GB of memory runs it well. One copy at a time: two copies with the same token disturb each other.

### Free, on Render

[Deploy to Render](https://render.com/deploy?repo=https://github.com/propagon/propagon) reads `render.yaml` of this repository
and asks for one thing, the token. The free plan has 512 MB of memory and a tenth of a processor, and it sleeps after 15
minutes without a message. The first answer after a pause takes about a minute, a simulation about half a minute.

### Railway

Deploy from the GitHub repository `propagon/propagon` and add two variables, `TELEGRAM_BOT_TOKEN` and
`RAILWAY_DOCKERFILE_PATH` = `bot/Dockerfile`.

### Settings

| Variable | Meaning | Default |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | From @BotFather | required |
| `PUBLIC_URL` | The https address of the service. Telegram then calls the bot (webhook). Without it the bot asks Telegram for messages, which needs no address and no open port | none |
| `PORT` | Port of the web server for webhook and health check (`/health`) | 8080 |
| `BOT_JOB_SECONDS`, `BOT_JOB_MEMORY_MB` | Limits of one job | 120, 1500 |
| `BOT_JOB_THREADS` | Processor threads of one job | 2 |
| `BOT_JOBS_AT_ONCE`, `BOT_QUEUE` | Jobs side by side, jobs that may wait | 1, 30 |
| `BOT_JOBS_PER_HOUR` | Jobs of one person in an hour | 20 |
| `BOT_CACHE` | Folder for downloaded maps | `~/.cache/propagon-bot` |

## Release news in a channel

`.github/workflows/telegram.yml` posts every new version to a Telegram channel. It does nothing until both of these
exist in the settings of the repository (Secrets and variables, Actions): the secret `TELEGRAM_BOT_TOKEN` and the
variable `TELEGRAM_CHANNEL` (for example `@propagon`). The bot must be an administrator of the channel.

## How it is kept safe

- Every simulation runs in a process of its own with a limit on time and memory, and without the token in its environment.
- A setup file can use only the options listed in `sims.ALLOWED`. Options that name files are refused, and sizes are capped.
- Each person can have 2 jobs at a time and 20 in an hour.
- Webhook calls are accepted only with the secret that Telegram repeats in a header.
- Nothing is stored about people. Map servers get the place rounded to about 100 m. `/privacy` says so in the bot.

## Tests

`python -m pytest bot/tests` runs the bot against a stand-in for Telegram's server, without internet.

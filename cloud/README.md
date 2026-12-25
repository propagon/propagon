# Propagon Cloud

Accounts for Propagon: everybody has a private page to run experiments, keep them with their results, come back later
and download any of it. Before a run starts, the page says how long it takes and how much memory it needs; when that is
more than the free machine has, it says so and offers a larger one with its price.

| Part | What it does | Made with |
|---|---|---|
| `nginx/` | The only part that the internet reaches: pages, encryption, limits, downloads | nginx |
| `web/` | The pages | JavaScript, without a build step |
| `api/` | Accounts, experiments, results, credit, the queue | NestJS on Express, Node.js, PostgreSQL |
| `worker/` | Runs the simulations, each in a process of its own | Python and the simulator |
| `client/propagon_cloud.py` | The same from a program or the command line | Python, one file |

The charts, the map and the fonts are those of the desktop app; the 38 studies come from `desktop/propagon_desktop`.

## Start it

You need a server with Docker, at least 2 processors and 4 GB of memory (4 processors and 8 GB are better).

```
git clone https://github.com/propagon/propagon && cd propagon/cloud
./start.sh
docker compose exec api npm run -s cli invite you@example.com
```

`start.sh` asks for the domain, writes the secrets to `.env` and starts everything. With a domain that points to the
server, the certificate of Let's Encrypt arrives by itself. Without one, the server is at http://localhost. The last
command prints the link with which the first person chooses a password.

- **Update:** `git pull && ./start.sh`. The database is brought up to date by itself.
- **Emails:** set `SMTP_URL` and `MAIL_FROM` in `.env`; until then the links are only in `docker compose logs api`.
- **Who may join:** `SIGNUP=invite`, `open` or `closed`.
- **Backup:** `scripts/backup.sh` every night, `scripts/restore.sh FOLDER` to go back. Copy `backups/` to another computer.
- **People:** `docker compose exec api npm run -s cli` lists the commands: invite, users, quota, runs, credit, block.
- **Check:** `python scripts/check.py` goes through the whole server as two users, and deletes them again.

`.env.example` explains every setting.

## Expensive runs

`api/machines.json` lists the machines: processors, memory, longest run, price per hour. The first one is free. **The
prices in it are examples; choose your own before anybody pays.** The other machines are workers on other computers:

```
SERVER_URL=https://cloud.example.com WORKER_TOKEN=... MACHINE=large docker compose -f worker.compose.yml up -d --build
```

with the token of the server's `.env`, and the address of that computer in `WORKERS_FROM` there. With a graphics card,
add `GPU=1 GPU_BACKEND=torch` and `-f worker.gpu.yml`.

- **A computer that only runs while it is needed:** put the address that starts it in `"wake"` in `machines.json`, and its
  token in `WAKE_TOKEN`. When a run waits for the machine, the server sends a POST there. `IDLE_MINUTES=10` (and `RESTART=no`)
  ends the worker after ten minutes without work; the computer must then switch itself off.
- **Money:** before a paid run starts, the most that it can cost is set aside. Afterwards only the time it took is charged,
  and a run that failed costs nothing. A balance can never go below zero. `cli credit EMAIL DOLLARS` gives credit.
  To sell it, set `STRIPE_SECRET_KEY` and `STRIPE_WEBHOOK_SECRET`; the webhook is `/api/credit/webhook` with the events
  `checkout.session.completed` and `checkout.session.async_payment_succeeded`.
- **The estimates** come from `worker/propagon_worker/costs.json`, measured with `tools/measure_costs.py` and
  `tools/measure_channel.py`, one setting at a time. After three finished runs of a kind, the server corrects them with
  what those took. They are ranges, not promises: a run stops at the limit that was chosen.

## How it keeps data safe

- Passwords are stored with Argon2id; sessions, links and tokens only as hashes. The session cookie cannot be read by
  scripts, and requests from other sites are refused. A token for programs cannot change the account.
- Every query names the user, and somebody else's experiment answers "does not exist".
- Simulations are settings, never code of users. Each one runs without network secrets, with limits on time, memory and
  file sizes, in a container that reaches neither the database nor the files.
- The server records the SHA-256 of every file (the API shows it), and removes a deleted file from the disk within a minute.

## Work on it

```
cd api && npm ci && npm test          # needs PostgreSQL: TEST_DATABASE_URL, whose content is deleted
PYTHONPATH=cloud/worker:desktop:bot python -m pytest cloud/worker/tests     # from the repository
```

The API is described at `/api/docs` of a running server.

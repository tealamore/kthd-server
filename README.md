# KTHD backend

Small Flask + SQLite API for the KTHD Android app. The endpoints the app
calls are specified in [CONTRACT.md](CONTRACT.md). All of them are built.

## Request size

Request bodies over 1 MiB get `413` (change with `MAX_CONTENT_LENGTH`, in
bytes). This keeps one bad client from filling the disk through `/error`.

## Run locally

```bash
pip install -r requirements.txt
python wsgi.py                      # http://localhost:8000
python -m unittest discover tests   # 61 tests
```

The database file is created at `data/jitai.db` (change with `DATABASE_PATH`).

## Run with Docker and test from your phone

Needs Docker Desktop (Windows/Mac) or Docker Engine (Linux).

```bash
docker compose up --build        # add -d to run in the background
```

The server runs at `http://localhost:8000` with API key `devkey` and admin
key `devadmin`. To use other keys:
`JITAI_API_KEY=abc ADMIN_KEY=xyz docker compose up --build`
(in Windows PowerShell, set them with `$env:JITAI_API_KEY="abc"` first).

The database is kept in a Docker volume, so it survives restarts and
rebuilds. Useful commands:

```bash
docker compose logs -f                                  # watch requests
docker compose run --rm api python -m unittest discover tests
curl -H "X-Admin-Key: devadmin" http://localhost:8000/admin/backup -o backup.db
docker compose down -v                                  # stop AND wipe the database
```

### Point your phone at it

1. **Find your PC's local IP address.**
   - Windows: run `ipconfig` and look for *IPv4 Address* under your Wi-Fi
     adapter (e.g. `192.168.1.23`).
   - Mac: `ipconfig getifaddr en0`
   - Linux: `hostname -I`
2. **Test it from the phone's browser:** open
   `http://192.168.1.23:8000/health`. You should see `{"status": "ok"}`.
3. **Set the app's server URL** to `http://192.168.1.23:8000` and send
   `X-API-Key: devkey`.

If step 2 doesn't load:
- **Firewall.** Windows may ask to allow Docker the first time. Allow it
  on *Private* networks. If you missed the prompt, allow inbound TCP port
  8000 in Windows Defender Firewall. Also make sure Windows thinks your
  Wi-Fi is a *Private* network, not *Public*.
- **Wrong network.** The phone has to be on the same Wi-Fi as the PC, not
  mobile data, a guest network, or a VPN.
- **University or office Wi-Fi** (eduroam and similar) often blocks devices
  from talking to each other. Use a home network, or the tunnel below.
- **The IP changed.** Home routers can hand out a new IP after a reboot.
  Re-check step 1.

### Plain HTTP and your app

This local setup is `http://`, not `https://`, and phones block plain HTTP
in apps by default:
- **Android** (9+): allow cleartext traffic for debug builds only, e.g.
  `android:usesCleartextTraffic="true"` in a debug manifest or a
  network-security config. Keep it out of release builds.
- **iOS**: App Transport Security may block it. Add an ATS exception for
  development (e.g. `NSAllowsLocalNetworking`). iOS 14+ also asks the user
  for *Local Network* permission (`NSLocalNetworkUsageDescription`).

To skip all of this, or if your Wi-Fi blocks local traffic, use a free
HTTPS tunnel instead:
```bash
cloudflared tunnel --url http://localhost:8000
```
It prints an `https://….trycloudflare.com` URL that works from any phone on
any network while the command is running. Install `cloudflared` from
Cloudflare first. Anyone with that URL can reach your server, so keep the
API key set.

## Settings (environment variables)

| Variable        | Default         | Meaning |
|-----------------|-----------------|---------|
| `DATABASE_PATH` | `data/jitai.db` | Where the SQLite file lives. Must be on a persistent disk in production. |
| `JITAI_API_KEY` | *(empty)*       | If set, every request except `/health` and `/admin/*` needs header `X-API-Key: <value>`. Set it in production: the app has the same key built in and sends it on every request. |
| `ADMIN_KEY`     | *(empty)*       | Turns on `GET /admin/backup` (header `X-Admin-Key: <value>`). Keep it off the phone. |
| `SQLITE_JOURNAL_MODE` | `DELETE`  | Leave as is on PythonAnywhere (network disk). `WAL` is only safe on a local disk. |
| `PORT`          | `8000`          | Port for `python wsgi.py`. |

## API

See [CONTRACT.md](CONTRACT.md) for request and response details.

### `POST /decision`
Makes the notify / don't-notify decision for a context with the Thompson
sampling policy in CONTRACT.md (Bandit Model), using the global bandit and,
if the participant has one, theirs. The context and decision are saved in
`observations` before the response is sent. Doesn't require a consent first,
because the phone can send it before its queued `/consent` arrives. A repeat
`context_id` gets the stored decision back.

### `POST /reward`
Applies a backend decision's reward to the global and participant bandits
(creating the participant's from the prior on their first reward) and saves
it on the `observations` row. Each `context_id`'s reward is applied at most
once, whichever request delivers it; a repeat gets `200` and changes nothing.
An unknown `context_id`, or one from another device, gets `404`. The update
runs under SQLite's write lock (`write_transaction` in `app/db.py`), so
concurrent rewards can't overwrite each other's changes to the global bandit.

### `POST /bandit/sync`
Takes the phone's pending observations, stores any context the server hasn't
seen, and applies each reward to the global and participant bandits at most
once per `context_id` (the same guard `/reward` uses). If the phone reports
its own decision for a context the server decided, the phone's decision
replaces it and the server's is marked as not delivered. Observations whose
`context_id` belongs to another device are skipped. Returns the policy and the
current global and participant bandits. `local_bandits` is accepted but not
checked yet.

### `POST /consent`
Saves the consent in `consent_records` with the server's `received_at`.
`consent_time_utc` must include a timezone and is stored in UTC. Bad requests
get `400` and nothing is saved. If the device has already consented, the new
consent isn't saved: it's logged to `error_reports` (with `"source": "server"`)
and still gets `200`.

### `POST /task`
Saves a completed task in `tasks`: its name as typed, whether it was a focused
task, its start and end, `duration_sec`, and the seconds spent in each app
category (stored as JSON). The same task (device, `task_id` and `started_at`)
is saved once, whatever key it comes with. A task that ends before it starts,
a name over 500 characters, or more than 64 categories get `400`.

### `POST /participant/delete`
Deletes everything stored for the device in one transaction: consent records,
observations, tasks, the participant's bandit, and error reports whose `device_id`
is that device (or that mention the ID anywhere, for bodies that aren't valid
JSON). Rewards already applied to the global bandit stay in it. Returns `200`
even if there was nothing to delete. A later `/consent` starts fresh.
Downloaded backups (`/admin/backup`) aren't touched; delete the participant
from those copies yourself if the study's deletion policy requires it.

### `Idempotency-Key`
Requests with a key already seen get the original response back and aren't
processed again. Keys and their responses are kept in `idempotency_keys`.
Only successful responses are stored, so a request that failed can be retried
with the same key. New endpoints get this by adding `@idempotent` and not
calling `commit()` themselves.

### `POST /error`
The app reports failed requests here. The raw body is saved to the
`error_reports` table as-is (no validation), with the server's
`received_at`, and logged at error level. A repeat `Idempotency-Key` is not
saved twice. Always returns `200` with `{"success": true}`.

### `GET /health`
→ `{"status": "ok"}`. Doesn't need the API key.

### `GET /admin/backup`
Downloads a consistent copy of the whole database, safe even while the app
is writing. Needs header `X-Admin-Key`. If `ADMIN_KEY` isn't set, the
endpoint is off (`404`).
```bash
curl -H "X-Admin-Key: YOUR_ADMIN_KEY" https://YOURNAME.pythonanywhere.com/admin/backup -o backup.db
```

## Changing the bandit policy

The policy settings (alpha, probability clamps, noise variance, `APP_TYPES`,
reward weights, prior) are in `app/policy.py`; the math is in `app/bandit.py`
and must match the phone's `BanditMath.kt`. Change a setting and bump
`POLICY_VERSION` in the same commit: the server refuses to start if the stored
settings for the current version don't match. Every policy version is kept in
the `policies` table, and every decision stores the version it used.

Rebuilding the bandits after a policy change isn't implemented yet (it comes
with `/bandit/sync`), so for now the server also refuses to start if bandits
from an older version exist.

## Deploying to Fly.io

`fly.toml` has the settings. You need the `fly` command line tool and a
Fly.io account.

1. **Make two secret keys**, running this twice:
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
   The first is the API key, which goes in the phone app. The second is the
   admin key, which only you keep.
2. **Create the app** from this folder without deploying yet:
   `fly launch --no-deploy --copy-config`. Pick an app name; it replaces
   `app` in `fly.toml`.
3. **Create the volume** for the database, in the same region as the app:
   `fly volumes create kthd_data --region iad --size 1`.
4. **Set the keys** (they're stored encrypted by Fly, not in the repo):
   `fly secrets set JITAI_API_KEY=... ADMIN_KEY=...`.
5. **Deploy:** `fly deploy`. Keep it at one machine (`fly scale count 1`),
   because the SQLite volume can only be attached to one.
6. **Check:** `https://YOUR-APP.fly.dev/health` should show
   `{"status": "ok"}`. `fly logs` shows errors.

Build the phone app with `kthd.apiBaseUrl=https://YOUR-APP.fly.dev/` and
`kthd.apiKey` set to the API key. Download backups with `/admin/backup` as
below, using the `fly.dev` address.

## Deploying to PythonAnywhere

Below, replace `YOURNAME` with your PythonAnywhere username.

1. **Make two secret keys** on your own computer, running this twice:
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
   The first is the API key, which goes in the phone app. The second is the
   admin key, which only you keep.
2. **Upload the code.** On the **Files** tab, upload `jitai-backend.zip`
   into `/home/YOURNAME/`.
3. **Unzip it and install the packages.** Open a **Bash console** from the
   Consoles tab and run:
   ```bash
   unzip jitai-backend.zip
   mkdir -p ~/jitai-data
   mkvirtualenv --python=python3.13 jitai
   pip install -r ~/jitai-backend/requirements.txt
   cd ~/jitai-backend && python -m unittest discover tests
   ```
   (If 3.13 isn't offered, use the newest Python 3.10 or later and pick that
   same version in step 4.)
4. **Create the web app.** On the **Web** tab, click *Add a new web app* →
   *Manual configuration* → Python 3.13. Don't pick "Flask"; that option
   generates a starter app you don't need.
5. **Point it at the virtualenv.** On the Web tab, under *Virtualenv*,
   enter `jitai`.
6. **Edit the WSGI file.** On the Web tab, click the *WSGI configuration
   file* link, delete **everything** in it, and paste:
   ```python
   import os, sys

   os.environ["DATABASE_PATH"] = "/home/YOURNAME/jitai-data/jitai.db"
   os.environ["JITAI_API_KEY"] = "PASTE_API_KEY_HERE"
   os.environ["ADMIN_KEY"] = "PASTE_ADMIN_KEY_HERE"

   sys.path.insert(0, "/home/YOURNAME/jitai-backend")
   from wsgi import app as application
   ```
   Save it.
7. **Turn on HTTPS only.** On the Web tab, switch on *Force HTTPS*.
8. **Reload and check.** Click the green *Reload* button, then open
   `https://YOURNAME.pythonanywhere.com/health`. It should show
   `{"status": "ok"}`. If it doesn't, the *Error log* link on the Web tab
   shows why.

Point the phone app at `https://YOURNAME.pythonanywhere.com` and send
`X-API-Key` on every request.

### During the study

- **The day the study starts:** on the Web tab, click *Run until 1 month
  from today*. Free web apps stop after a month without this.
- **Every day:** download a backup with the curl command under
  `GET /admin/backup` and keep the copies. Analyze a downloaded copy, not
  the live file.
- **Don't open the live database file from a PythonAnywhere console while
  the study is running.** Consoles run on different machines from the web
  app, and SQLite on a shared network drive is where locking problems
  come from. Use the backup endpoint instead.
- **After changing code or the WSGI file:** click *Reload* on the Web tab.

### Other hosts

On a host with a local persistent disk (Railway or Fly.io with a volume, or
a VM), set `DATABASE_PATH` to a path on that disk, optionally set
`SQLITE_JOURNAL_MODE=WAL`, and start with
`gunicorn -w 2 -b 0.0.0.0:$PORT wsgi:app`. Hosts that wipe the disk on
restart (Cloud Run, Render free) will lose the database.

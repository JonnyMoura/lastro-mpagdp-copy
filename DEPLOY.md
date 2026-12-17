# Lastro-MPAGDP – Server Installation and Deployment Guide (Claude version)

This version replaces the old guide, which was written for the self-hosted Qwen model. Claude now writes the answers over the API. The server runs only:

- the Flask backend, under gunicorn;
- the knowledge graph, in memory;
- the small `bge-m3` model on Ollama, which embeds each question for semantic search;
- Caddy.

## 0. Server size

| | Minimum | Comfortable |
|---|---|---|
| CPU | 4 vCPU | 6 vCPU |
| RAM | 8 GB | 10 GB |
| Disk | 40 GB NVMe | 50 GB NVMe |
| GPU | not needed | not needed |

- **RAM.** The graph takes about 1.5 GB. During the 04:00 rebuild it briefly takes about 3 GB. bge-m3 takes about 1.3 GB, and the system about 1 GB.
- **Webdock.** A Custom VPS with 4 vCPU / 8 GB / 50 GB costs about €16/month. VPS Pro (6 vCPU / 10 GB / 40 GB) costs about €20/month.
- **API cost.** Claude is billed per use: about $0.045 per answered question with Sonnet 5.5 and about $0.0001 per search with Haiku 5.5. Set a monthly spend limit in the Anthropic Console (Settings → Limits).

## 1. Before deploying (on the development machine)

1. Merge the working branch into the branch the server will pull from.
2. `requirements.txt` is a full `pip freeze` of the tested venv (61 packages, every one pinned; all install on Linux with Python 3.11–3.13). If you add or upgrade a package, test locally first, then run `pip freeze > requirements.txt` again and check the diff before committing it. On Windows PowerShell 5.1 use `pip freeze | Out-File -Encoding ascii requirements.txt`, because plain `>` writes UTF-16, which pip on Linux cannot read.

The repository already contains the database (`backend/database/lastro.db`) and the semantic-search vectors (`backend/database/embeddings/`), so nothing has to be copied by hand.

## 2. Server preparation

```bash
sudo apt update
sudo apt install -y debian-keyring debian-archive-keyring apt-transport-https curl git gnupg
```

Add Caddy's repository and install it. The old guide skipped the second line, the one that adds the repository list, so `apt install caddy` could fail.

```bash
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo chmod o+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg
sudo chmod o+r /etc/apt/sources.list.d/caddy-stable.list
sudo apt update
sudo apt install -y caddy
```

Install the Python tools. The backend needs **Python 3.11, 3.12 or 3.13**: for these, every package in `requirements.txt` has a ready-made Linux build. On **Python 3.14** (newer Ubuntu releases), `numpy`, `scipy` and `contourpy` have no such build, and pip fails trying to compile scipy ("Unknown compiler(s): gfortran"). Section 4 shows how to use Python 3.12 in that case.

```bash
sudo apt install -y python3-pip python3-dev python3-venv build-essential libssl-dev libffi-dev python3-setuptools
```

If Nginx is installed, stop it so it doesn't take ports 80/443 from Caddy:

```bash
sudo systemctl stop nginx
sudo systemctl disable nginx
```

## 3. Ollama (embeddings only)

```bash
curl -fsSL https://ollama.com/install.sh | sh
systemctl status ollama          # should be "active (running)"; it listens on 127.0.0.1:11434
ollama pull bge-m3               # ~1.2 GB; the only model needed
```

If `systemctl status ollama` says the unit doesn't exist, create the service as described in "Adding Ollama as a startup service" at https://docs.ollama.com/linux, then run `sudo systemctl enable --now ollama`.

There is no Qwen model to pull, and no `generateModel.py` / `generateRouterModel.py` to run; both scripts have been removed.

## 4. Application setup

**Important:** cloning without authentication needs a **public** repository. For a private one, use a GitHub deploy key or a personal access token.

```bash
cd /home/admin
git clone <repository URL> lastro-mpagdp
cd lastro-mpagdp/backend
python3 --version
```

If it says 3.11, 3.12 or 3.13, create the environment with the system Python:

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

If it says 3.14 or newer, use Python 3.12 through `uv`, which installs its own Python in your home folder and leaves the system one alone:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv python install 3.12
uv venv --seed --python 3.12 env
source env/bin/activate
python --version                  # Python 3.12.x
pip install -r requirements.txt
```

Either way, the install should only download packages. If pip starts compiling ("Preparing metadata … meson"), the Python version is wrong.

Keep the live database **outside** the git checkout. The nightly update writes to it, and inside the checkout that blocked `git pull`, which is why the old guide needed `git restore .`.

```bash
sudo mkdir -p /var/lib/lastro
sudo cp database/lastro.db /var/lib/lastro/lastro.db
sudo chown -R admin: /var/lib/lastro   # "admin:" = admin's own login group (on Webdock there is no group called "admin")
```

Create the configuration file:

```bash
nano .env
```

Paste this, fill in the four secrets and the frontend addresses, then save (Ctrl+O, Enter, Ctrl+X):

```ini
# --- secrets ---
VIMEO_TOKEN=
GOOGLE_SHEETS_URL=
ANTHROPIC_API_KEY=
# generate with: openssl rand -hex 32
ADMIN_TOKEN=

# --- server ---
DATABASE_PATH=/var/lib/lastro/lastro.db
# exact frontend addresses, comma separated, no trailing slash
ALLOWED_ORIGINS=https://lastro.net,https://www.lastro.net,https://YOUR-PROJECT.vercel.app
TRUST_PROXY_HOPS=1
ENABLE_EXPLORE_PAGE=0

# --- models ---
LLM_PROVIDER=anthropic
ANTHROPIC_SEARCH_MODEL=claude-haiku-5-5
OLLAMA_EMBED_URL=http://localhost:11434/api/embed
```

Everything else uses the defaults in the code: `ANTHROPIC_MODEL=claude-sonnet-5-5`, `ANTHROPIC_EFFORT=low`, `ANSWER_WORKERS=4`, `ANSWER_QUEUE_MAX=20`, `RUN_SCHEDULER=1`. Add a line only to change one of them. Do not set `MAX_CONCURRENT_GENERATIONS`: it already matches `ANSWER_WORKERS`, and a lower value makes the answer workers wait for each other.

Protect the file, since it holds the API key:

```bash
chmod 600 .env
```

## 5. First run (manual check)

Always start gunicorn with the config file. It sets 1 worker, 8 threads, a 1000 s timeout and `127.0.0.1:8000`.

```bash
gunicorn -c gunicorn.conf.py app:app
```

Startup takes **about 1.5–3 minutes** while the knowledge graph is built. Until then, requests time out or Caddy returns 502. From a second terminal:

```bash
curl http://127.0.0.1:8000/project-count      # {"project_count": ...}
```

Stop it with Ctrl+C once it answers.

> Do **not** use the old `--workers 4 --threads 2 --timeout 60`:
> - each worker would build its own graph (~6 GB);
> - answers are kept in one worker's memory, so a visitor polling a different worker would get "Pergunta indisponível";
> - the 04:00 update would run 4 times;
> - slow requests would be killed after 60 s.

## 6. Caddy (reverse proxy)

```bash
sudo nano /etc/caddy/Caddyfile
```

**Option 1: public IP only (HTTP).**

```caddy
http://45.136.71.59 {
    encode zstd gzip
    reverse_proxy 127.0.0.1:8000
}
```

**Option 2: domain name (HTTPS is automatic).** The domain's DNS A record must point to the server first.

```caddy
lastrotest.vps.webdock.cloud {
    encode zstd gzip
    reverse_proxy 127.0.0.1:8000

    log {
        output file /var/log/caddy/lastro.log
        format console
    }
}
```

```bash
sudo systemctl enable --now caddy
sudo systemctl reload caddy
```

If a firewall is active, open the web ports:

```bash
sudo ufw allow 80,443/tcp
```

## 7. Backend as a systemd service

```bash
sudo nano /etc/systemd/system/lastro.service
```

```ini
[Unit]
Description=Gunicorn instance for Lastro
After=network-online.target ollama.service
Wants=network-online.target ollama.service

[Service]
User=admin
WorkingDirectory=/home/admin/lastro-mpagdp/backend
Environment="PATH=/home/admin/lastro-mpagdp/backend/env/bin:/usr/bin"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/home/admin/lastro-mpagdp/backend/env/bin/gunicorn -c gunicorn.conf.py app:app
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now lastro
journalctl -u lastro -f            # follow the logs; Ctrl+C to leave
```

The log shows one line per Claude call, with its tokens and time. That is useful for keeping an eye on cost.

## 8. Frontend

The frontend is built with the backend's address baked in. You need Node.js 18 or newer, either on your own machine or on the server.

```bash
cd frontend
npm ci
VITE_API_URL=https://lastrotest.vps.webdock.cloud/ npm run build     # output in frontend/dist/
```

- Always pass `VITE_API_URL` on the command line. On the development machine, `frontend/.env.local` points to `http://127.0.0.1:5000/`, and a build without the variable would send visitors' browsers to their own computer.
- Upload `dist/` to wherever the site is hosted. The site's address must be listed in `ALLOWED_ORIGINS` in the backend `.env`.

If you host the site on this same VPS, copy the build somewhere Caddy can read. Caddy runs as its own user and usually can't read `/home/admin`.

```bash
sudo mkdir -p /var/www/lastro
sudo cp -r dist/. /var/www/lastro/
```

Then add a block to the Caddyfile and reload Caddy (`sudo systemctl reload caddy`):

```caddy
lastro.net {
    encode zstd gzip
    root * /var/www/lastro
    try_files {path} /index.html
    file_server
}
```

## 9. Updating the application

```bash
cd /home/admin/lastro-mpagdp
git pull
cd backend
source env/bin/activate
pip install -r requirements.txt
sudo systemctl restart lastro
```

- `git restore .` is no longer needed: the live database is outside the checkout.
- After a restart, answers are unavailable for the ~1.5–3 minutes the graph takes to build.
- If the frontend changed, rebuild it and upload or copy it again (section 8).

## 10. Data refresh and semantic search

- **Every night at 04:00 (server time),** the backend fetches the spreadsheet and rebuilds the graph by itself. A manual refresh is also possible:

  ```bash
  curl -X POST -H "Authorization: Bearer <ADMIN_TOKEN>" http://127.0.0.1:8000/fetch-csv
  ```

- **The semantic-search vectors are not rebuilt by the nightly job.** New videos are found by name, place and keywords right away, but only reach search by meaning after this is run. It takes a while, so run it weekly or after large imports:

  ```bash
  cd /home/admin/lastro-mpagdp/backend
  source env/bin/activate
  python -m database.buildChunkEmbeddings
  sudo systemctl restart lastro
  ```

  It rewrites `backend/database/embeddings/`, which is tracked in git. If a later `git pull` refuses because of those files, run `git stash`, then `git pull`, then `git stash pop`.

## 11. Quick checks

| What | Command / expected |
|---|---|
| backend up | `curl http://127.0.0.1:8000/project-count` returns a count |
| Ollama up | `systemctl status ollama`; `ollama list` shows `bge-m3` |
| backend logs | `journalctl -u lastro -n 100` |
| Caddy logs | `journalctl -u caddy -n 50` or `/var/log/caddy/lastro.log` |
| memory | `free -h` (expect ~3–4 GB used, ~6 GB during the 04:00 rebuild) |

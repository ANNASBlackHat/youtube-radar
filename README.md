# YouTube Radar

Config-driven YouTube outlier discovery and monitoring pipeline (English, long-form videos first), backed by MongoDB, Telegram alerts, and optional Google Colab execution via `colab-onepercent`.

## Project Layout

```text
config/niches.yaml          # Niche definitions (starts with space_science)
src/youtube_radar/config.py # Pydantic Settings, NicheConfig, AppConfig loaders
scripts/colab_run.py        # Helper CLI to sync & run jobs via colab-onepercent
tests/test_config.py        # Config & environment unit tests
```

## Local Setup

Requires Python `>=3.10`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/test_config.py
```

Or run tests directly without installing:

```bash
PYTHONPATH=src pytest tests/test_config.py
```

## Environment Variables (`.env`)

Copy your credentials into a local `.env` file (gitignored). Optional keys may stay blank for offline development and tests; call `settings.validate_live_run()` before live API runs.

```dotenv
YOUTUBE_API_KEY=
MONGODB_URI=
TELEGRAM_TOKEN=
TELEGRAM_CHAT_ID=
GEMINI_API_KEY=
```

## Niche Configuration

Niches live in [config/niches.yaml](config/niches.yaml). The default `space_science` niche is configured for:

- `language: "en"`
- `format: "long"`
- Discovery windows: `published_after_hours: 48`, `snapshot_max_age_hours: 72`
- Loose Step 1 channel filters: small `<10k` subs, medium `10k-100k`, large `>100k` only if median `<15k`, new channel `<60` days
- `ttl_days: 30`

## Running on Google Colab (`colab-onepercent`)

Use [scripts/colab_run.py](scripts/colab_run.py) to sync the repository, install dependencies, optionally upload `.env` securely (`chmod 600` on the VM), and run a module or script:

```bash
# Run a module on a named persistent session with .env uploaded and cleaned up afterward
python scripts/colab_run.py \
  --session youtube-radar \
  --upload-env \
  --cleanup-env \
  --module youtube_radar.jobs.discover

# Preview commands without touching a Colab VM
python scripts/colab_run.py --dry-run --upload-env --module youtube_radar.jobs.discover

# Run a standalone script on an ephemeral VM via `colab-onepercent run`
python scripts/colab_run.py --ephemeral --script scripts/smoke_test.py

# Stop a persistent session when done to avoid wasting compute units
colab-onepercent stop -s youtube-radar
```

> Note: `--upload-env` is only enabled in session mode so secrets are transferred via file upload (`chmod 600`) instead of command-line arguments.

## Running on Kaggle (Scheduled Daily)

Add your keys as **Kaggle Notebook Secrets** (`YOUTUBE_API_KEY`, `MONGODB_URI`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`, `MONID_API_KEY`). `load_settings()` automatically detects Kaggle (`KAGGLE_KERNEL_RUN_TYPE` / `/kaggle/working`) and reads them via `kaggle_secrets.UserSecretsClient`:

```bash
git clone https://github.com/ANNASBlackHat/youtube-radar.git
cd youtube-radar
pip install -q -e .
python -m youtube_radar.pipeline.runner --mode cycle --niche space_science --storage mongo --json
```

`--mode cycle` drains any pending Telegram feedback button clicks, runs discovery + snapshots, evaluates & sends alerts, checks topic alerts, and updates keyword bandit rewards in a single scheduled pass.

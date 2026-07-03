# Price Estimation — Metrocuadrado `precio_m2` Pipeline

A compliant data pipeline that scrapes Metrocuadrado bodega (warehouse) listings, stores them in MongoDB, and trains a leakage-safe `KNeighborsRegressor` to predict `precio_m2` (price per built m²).

This project is being built via [OpenSpec](https://github.com/Fission-AI/OpenSpec) spec-driven development. The full design and requirements live in [`openspec/changes/add-metrocuadrado-knn-m2-pipeline/`](openspec/changes/add-metrocuadrado-knn-m2-pipeline/) — read `proposal.md`, `design.md`, and `specs/metrocuadrado-pipeline/spec.md` for the authoritative behavior spec. This README is the practical setup/usage guide; see [`CLAUDE.md`](CLAUDE.md) for guidance aimed at Claude Code specifically.

## Compliance

This scraper only collects data it is permitted to collect:

- Every fetch is checked against `robots.txt` before the request is made. Disallowed URLs (e.g. `/detail/`) are never fetched.
- No CAPTCHA solving, Incapsula/anti-bot bypass, authentication bypass, paywall bypass, or private-API use. If an anti-bot challenge is detected, the scraper stops for that URL rather than working around it.
- All required listing fields (`title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`) are read from the `initialResults` JSON already embedded in the permitted search-results page — individual `/detail/` pages are never needed or crawled.

## The leakage rule (read this before touching the ML code)

`precio_m2 = mvalorventa / mareac`. Both `mvalorventa` (sale price) and `mareac` (constructed area) are required to build this target — but **`mvalorventa` must never be a production model input feature**. In the real-world prediction scenario, the sale price is exactly the unknown you're trying to estimate, so a model given the price to predict price-per-area isn't predicting anything.

- The production `train`/`predict` path uses a fixed feature allowlist that never contains `mvalorventa` (e.g. `mareac`, `marea`, `categoria`).
- `mareac` **is** allowed as a feature — by itself it doesn't reveal `mvalorventa`.
- A separate, explicitly opt-in `diagnostic-train` command exists to measure leakage on purpose. It is labeled `leakage_experiment: true`, writes its metrics to `DIAGNOSTIC_ARTIFACT_DIR` (never `MODEL_ARTIFACT_DIR`), and can never overwrite the production model.

## Setup

```bash
python -m venv .venv
# Windows (PowerShell / Git Bash):
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt   # or: pip install -e .
```

Copy `.env.example` to `.env` and fill in real values (never commit `.env`):

```bash
cp .env.example .env
```

You'll need a running MongoDB instance reachable at `MONGO_URI`.

## CLI commands

| Command | Purpose |
|---|---|
| `scrape` | Check robots policy, fetch permitted pages, parse listings, upsert into MongoDB (`midinmueble` dedup key), persist run metadata. |
| `scrape --dry-run` | Same as `scrape`, but prints summary counts and writes nothing to MongoDB. |
| `scrape --no-fetch` | Validates config and evaluates robots policy for the seed URL without requesting any page. |
| `enrich` | Recomputes `precio_m2` for stored documents; invalid/missing inputs are set to `null` (never deleted). |
| `train` | Trains the leakage-safe production KNN pipeline with Bayesian hyperparameter search; saves the model, metrics, hyperparameters, feature list, target definition, timestamp, and dataset size. |
| `diagnostic-train` | Runs the same pipeline **with `mvalorventa` included** as a feature, purely to quantify leakage. Labeled leakage-prone; never touches the production artifact. |
| `predict` | Loads the production model and returns `predicted_precio_m2` (plus `estimated_mvalorventa` when `mareac` is supplied). Never requires `mvalorventa` as input. |

Exact invocation flags will be finalized during implementation — see `tasks.md` in the OpenSpec change for the current checklist.

## Configuration reference

See `.env.example` for the full list of environment variables: MongoDB connection/collections (including `MONGO_RUNS_COLLECTION` for per-run scraping metadata), the Metrocuadrado seed URL and scraper identity/pagination settings (`SCRAPER_PAGE_SIZE`, `SCRAPER_MAX_PAGES`, `SCRAPER_DELAY_SECONDS`, `SCRAPER_TIMEOUT_SECONDS`), model artifact directories (`MODEL_ARTIFACT_DIR`, `DIAGNOSTIC_ARTIFACT_DIR`), and training configuration (`RANDOM_STATE`, `TEST_SIZE`, `CV_FOLDS`, `BAYES_N_ITER`, `MIN_TRAINING_ROWS`).

## Testing

```bash
pytest
```

Tests cover robots.txt allow/disallow behavior, fixture-based parser extraction, MongoDB upsert behavior, `precio_m2` calculation and null-handling, the default pipeline excluding `mvalorventa`, diagnostic-pipeline leakage labeling, and end-to-end training on synthetic data.

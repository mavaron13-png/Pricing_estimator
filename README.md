# Price Estimation — Metrocuadrado `precio_m2` Pipeline

A compliant data pipeline that scrapes Metrocuadrado bodega (warehouse) listings, stores them in MongoDB, and trains a leakage-safe `KNeighborsRegressor` to predict `precio_m2` (price per built m²).

This project is being built via [OpenSpec](https://github.com/Fission-AI/OpenSpec) spec-driven development. The full design and requirements live in [`openspec/changes/add-metrocuadrado-knn-m2-pipeline/`](openspec/changes/add-metrocuadrado-knn-m2-pipeline/) — read `proposal.md`, `design.md`, and `specs/metrocuadrado-pipeline/spec.md` for the authoritative behavior spec. This README is the practical setup/usage guide; see [`CLAUDE.md`](CLAUDE.md) for guidance aimed at Claude Code specifically.

## Compliance

This scraper only collects data it is permitted to collect:

- Every fetch is checked against `robots.txt` before the request is made. Disallowed URLs (e.g. `/detail/`) are never fetched.
- No CAPTCHA solving, Incapsula/anti-bot bypass, authentication bypass, paywall bypass, or private-API use. If an anti-bot challenge is detected, the scraper stops for that URL rather than working around it.
- All required listing fields (`title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`) are read from the `initialResults` JSON already embedded in the permitted search-results page — individual `/detail/` pages are never needed or crawled.

## Dataset provenance

The live site's Incapsula bot protection returns a CAPTCHA challenge to plain automated requests (confirmed directly — `scrape --dry-run` against the real seed URL triggers `anti_bot_detected: true` within one request). Per the compliance rules above, the scraper does not attempt to evade this. Until a fully compliant automated path exists (e.g. an approved API or a sanctioned crawling method), the current seed dataset was acquired **manually**, by reading listings off Metrocuadrado and Fincaraiz search-result pages via screenshots and transcribing them into JSON records matching the pipeline's schema. That file (`metrocuadrado_fincaraiz_manual_seed_dedup_v5.json`, 57 deduplicated records) was loaded with:

```bash
metrocuadrado-pipeline import-json --file metrocuadrado_fincaraiz_manual_seed_dedup_v5.json
```

`import-json` runs the same validation, `precio_m2` computation, and indexing as the automated scrape path — so manually-sourced and (future) scraped listings end up in an identical, trainable shape.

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
| `import-json --file <path>` | Imports a JSON array of listing records into MongoDB (e.g. hand-crafted seed data) -- validates required fields, computes `precio_m2` when missing, upserts by `midinmueble`, creates the same indexes as the scraper, and prints a `matched`/`modified`/`upserted`/`total_input`/`db`/`collection` summary. Uses the MongoDB driver directly; `mongoimport` is never required. |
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

## Current production model results

Trained via `train` on the 57-record manually-sourced seed dataset above, with Bayesian-optimized `KNeighborsRegressor` hyperparameters and the leakage-safe feature set (`mareac`, `marea`, `categoria` — no `mvalorventa`):

```json
{
  "model_path": "models\\production\\model.joblib",
  "metrics": {
    "mae": 1261627.190993736,
    "rmse": 1715993.597500929,
    "r2": 0.23358998656654928
  },
  "best_params": {
    "knn__leaf_size": 10,
    "knn__metric": "manhattan",
    "knn__n_neighbors": 8,
    "knn__p": 2,
    "knn__weights": "uniform"
  }
}
```

An R² of ~0.23 means the model explains only a modest share of `precio_m2` variance — expected given the tiny dataset (57 rows, one category) and the narrow feature set. Treat this as a baseline, not a production-ready estimator.

## Roadmap: reducing MAE/RMSE and improving R²

The current feature set (`mareac`, `marea`, `categoria`) is too thin to capture what actually drives price per m² for a property. To meaningfully lower MAE/RMSE and raise R², the next step is more feature engineering — extending both the scraped/manually-sourced schema and the production feature allowlist with attributes such as:

- `number_baths`
- `years_of_construction` (property age)
- `number_parking_places`
- other structural/location attributes as they become available (e.g. number of floors, storage/office proportion, neighborhood-level indicators)

Any new feature added to the production allowlist must go through the same leakage-safety review as the existing ones (see "The leakage rule" above) — in particular, none of these candidate features are derived from `mvalorventa`, so they're safe to add without reintroducing target leakage. Expanding the dataset size (more listings, more categories) alongside these features will likely matter as much as the features themselves, given how small the current training set is.

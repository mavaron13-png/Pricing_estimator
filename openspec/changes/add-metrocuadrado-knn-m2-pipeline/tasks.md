## 1. Compliance & Fetch Layer

- [x] 1.1 Implement a robots policy checker using `urllib.robotparser`, loaded from the live `robots.txt` for the target host with fallback to the local `robots.txt` snapshot on fetch failure.
- [x] 1.2 Wrap `fetch_html` so every full target URL is checked with `can_fetch(user_agent, url)` before any request is made; skip and log disallowed URLs without requesting them.
- [x] 1.3 Add anti-bot/challenge detection (CAPTCHA markers, Incapsula challenge pages, abnormal blocked status codes) that stops collection for that URL without retry, header spoofing, proxy rotation, or CAPTCHA solving. Anti-bot detection SHALL include: HTTP 403, 429, 503 when body contains challenge markers, body markers: "Incapsula", "_Incapsula_Resource", "captcha", "Access Denied", "Request unsuccessful", unexpected redirect loops, HTML challenge pages without the expected Next.js payload

- [x] 1.4 Add structured logging for allowed fetches, skipped/disallowed URLs, and detected anti-bot responses.
- [x] 1.5 Add `METRO_BASE_URL`, `METRO_SEARCH_URL`, `SCRAPER_USER_AGENT`, and `SCRAPER_TIMEOUT_SECONDS` config, replacing the hardcoded `BASE_URL`/`SEARCH_URL`/`HEADERS`/`REQUEST_TIMEOUT` constants in `metrocuadrado_scraper.py`.

## 2. Scraper Extraction & Normalization

- [x] 2.1 Keep `extract_initial_results` / `_balanced_json_from_index` / `_decode_candidate` from `metrocuadrado_scraper.py` as the extraction base.
- [x] 2.2 Normalize `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`, `source_url`, `scraped_at`, coercing numeric fields to numeric types and leaving unparsable values as `null` without crashing the run.
- [x] 2.3 Ensure parsing warnings are logged per-listing and do not abort the overall scraping run.
- [x] 2.4 Add fail-closed behavior when neither live nor local robots policy can be loaded.
- [x] 2.5 Persist robots policy metadata per run: source, fetched_at, and hash.
- [x] 2.6 Validate realistic numeric ranges for `mvalorventa`, `mareac`, `marea`, and `precio_m2`.
- [x] 2.7 Flag outliers instead of deleting them by default.
- [x] 2.8 Add optional training-time filtering using configurable quantile bounds.
- [x] 2.9 Evaluate a `log1p(precio_m2)` target transform using `TransformedTargetRegressor`.
- [x] 2.10 Add controlled pagination using only the `from` query parameter.
- [x] 2.11 Add `SCRAPER_PAGE_SIZE`, `SCRAPER_MAX_PAGES`, and `SCRAPER_DELAY_SECONDS` config.
- [x] 2.12 Stop pagination on empty results, all-duplicate page, max pages, robots failure, or anti-bot detection.

## 3. MongoDB Persistence

- [x] 3.1 Define typed configuration (Mongo URI/DB/collection) loaded from environment variables or `.env`, failing fast with a clear error message if required config is missing.
- [x] 3.2 Implement upsert-by-`midinmueble` persistence that sets `created_at` on insert and refreshes `updated_at` on update, preserving `created_at` across updates.
- [x] 3.3 Skip records with a missing/empty `midinmueble` rather than inserting them.
- [x] 3.4 Create a unique MongoDB index on `midinmueble`.
- [x] 3.5 Create supporting indexes on `precio_m2`, `categoria`, `source_url`, and `scraped_at`.
- [x] 3.6 Add `MONGO_RUNS_COLLECTION` config (separate from `MONGO_COLLECTION`) and persist one run-metadata document per scrape (`run_id`, `started_at`, `finished_at`, `seed_url`, `robots_policy_source`, `robots_policy_hash`, `pages_attempted`, `pages_allowed`, `pages_skipped`, `listings_parsed`, `listings_upserted`, `anti_bot_detected`) into it.

## 4. Feature Engineering (`precio_m2`)

- [x] 4.1 Implement `precio_m2 = mvalorventa / mareac` computation as an idempotent enrichment step over stored documents.
- [x] 4.2 Set `precio_m2 = null` when `mareac` is missing, zero, `null`, or non-numeric.
- [x] 4.3 Set `precio_m2 = null` when `mvalorventa` is missing, zero, `null`, or non-numeric.
- [x] 4.4 Update MongoDB records in place with the computed/nulled `precio_m2` without deleting invalid rows.
- [x] 4.5 Provide a training-data loader that filters to documents with a valid numeric `precio_m2` only.


## 5. Leakage-Safe Production ML Pipeline

- [x] 5.1 Define the default production feature allowlist (e.g. `mareac`, `marea`, `categoria`) that structurally excludes `mvalorventa`; document in code why `mvalorventa` is excluded (it is mathematically part of the target).
- [x] 5.2 Build a `ColumnTransformer` (numeric scaling for `mareac`/`marea`, categorical encoding for `categoria`) feeding a `KNeighborsRegressor`, wrapped in a single `sklearn.pipeline.Pipeline`.
- [x] 5.3 Split data into train/test sets and ensure preprocessing is fit only on training folds (i.e. fit occurs inside cross-validation via the pipeline object, not on the full dataset beforehand).
- [x] 5.4 Implement Bayesian hyperparameter search (`skopt.BayesSearchCV` or equivalent) over `n_neighbors`, `weights`, `p`, `leaf_size`, and compatible distance metrics, with cross-validation optimizing a regression metric (negative MAE or negative RMSE).
- [x] 5.5 Add `MIN_TRAINING_ROWS` config; fail with a clear error before training if the dataset has fewer rows than this threshold.
- [x] 5.6 Bound the `n_neighbors` search space dynamically so its upper bound never exceeds the smallest training cross-validation fold size.
- [x] 5.7 Make `RANDOM_STATE`, `CV_FOLDS`, `TEST_SIZE`, and `BAYES_N_ITER` configurable via environment variables, with the regression scoring metric as a shared code-level default; use identically in the production and diagnostic training pipelines.
- [x] 5.8 Evaluate the selected best model on the holdout test set and compute MAE, RMSE, and R².
- [x] 5.9 Persist the production model as a `joblib` artifact under `MODEL_ARTIFACT_DIR`, requiring only the non-leakage feature allowlist at prediction time.

## 6. Diagnostic Leakage-Prone Pipeline

- [x] 6.1 Implement a diagnostic training path (separate function/command, not a flag on production `train`) that adds `mvalorventa` to its feature allowlist.
- [x] 6.2 Tag diagnostic run metadata with `leakage_experiment: true` and a human-readable warning label.
- [x] 6.3 Persist diagnostic metrics/model under `DIAGNOSTIC_ARTIFACT_DIR`, distinct from `MODEL_ARTIFACT_DIR`, and assert the production artifact is never written by this path.

## 7. Model & Metadata Persistence

- [x] 7.1 Save the trained production model (`joblib`) alongside a JSON sidecar containing best hyperparameters, metrics, feature list, target definition (`precio_m2 = mvalorventa / mareac`, with the leakage-exclusion note), training timestamp (UTC ISO 8601), and dataset size.
- [x] 7.2 Apply the same metadata persistence shape to diagnostic runs, stored under the diagnostic artifact path with the `leakage_experiment` label included.

## 8. CLI

- [x] 8.1 `scrape`: read config from environment/`.env`, scrape only robots-permitted URLs, upsert parsed records into MongoDB.
- [x] 8.2 Add `scrape --dry-run` to validate robots, fetch, parse, and summarize without writing to MongoDB.
- [x] 8.3 `scrape --no-fetch` to validate config and robots policy without requesting listing pages.
- [x] 8.4 `enrich`: recompute `precio_m2` for stored documents and update MongoDB safely (per Task 4).
- [x] 8.5 `train`: load valid-`precio_m2` data from MongoDB, run the leakage-safe pipeline with Bayesian optimization, evaluate, and persist the production artifact.
- [x] 8.6 `diagnostic-train`: run the leakage-prone diagnostic pipeline, labeled and stored separately; never overwrites the production artifact.
- [x] 8.7 `predict`: load the persisted production model and return a predicted `precio_m2` for supplied property attributes, without requiring `mvalorventa` as input.
- [x] 8.8 Prediction input schema test: `predict` succeeds without `mvalorventa`.
- [x] 8.9 Prediction input schema test: `predict` rejects or ignores `mvalorventa` and logs that production prediction does not use sale price.
- [x] 8.10 Prefer `pyproject.toml` with a console script entry point for the CLI.
- [x] 8.11 Add dev dependencies for tests, including `pytest` and `mongomock`.
- [x] 8.12 `import-json --file <path>`: read a JSON array of listing records, validate required fields (`title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`), compute `precio_m2` when missing, upsert by `midinmueble`, create the same indexes as the persistence layer, and print a JSON summary (`matched`, `modified`, `upserted`, `total_input`, `db`, `collection`) -- entirely via the MongoDB driver, never shelling out to `mongoimport`.

## 9. Tests

- [x] 9.1 Robots policy tests: allowed and disallowed sample URLs are correctly permitted/skipped before any fetch.
- [x] 9.2 Parser tests: extraction of `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria` from a saved HTML/JSON fixture.
- [x] 9.3 MongoDB upsert tests: duplicate `midinmueble` records update the existing document instead of duplicating it, preserving `created_at`.
- [x] 9.4 `precio_m2` tests: correct calculation for valid inputs and `null` handling for invalid/missing/zero `mvalorventa` or `mareac`.
- [x] 9.5 Default ML pipeline test: asserts the production feature set excludes `mvalorventa` and that training/prediction succeed without it.
- [x] 9.6 Diagnostic pipeline test: asserts the leakage-prone run is labeled correctly and writes to a separate artifact path from production.
- [x] 9.7 Synthetic-data training test: trains the full pipeline end-to-end on a small synthetic dataset and asserts numeric predictions are produced.
- [x] 9.8 Prediction schema test: `predict` succeeds without `mvalorventa`.
- [x] 9.9 Prediction schema test: `predict` rejects or ignores `mvalorventa` and logs that production prediction does not use sale price.
- [x] 9.10 `import-json` tests: valid import, duplicate `midinmueble` upsert, missing-`midinmueble` skip, and `precio_m2` computation when absent from the input.

## 10. Docs & Config

- [x] 10.1 Add a dependency manifest (`requirements.txt` and `pyproject.toml`) covering `requests`, `beautifulsoup4`, `pymongo`, `python-dotenv`, `scikit-learn`, `scikit-optimize`, `pandas`, `numpy`, `joblib`.
- [x] 10.2 Add `.env.example` with placeholder values only (no real credentials) documenting `MONGO_URI`, `MONGO_DB`, `MONGO_COLLECTION`, `MONGO_RUNS_COLLECTION`, `METRO_BASE_URL`, `METRO_SEARCH_URL`, `SCRAPER_USER_AGENT`, `SCRAPER_MAX_PAGES`, `SCRAPER_PAGE_SIZE`, `SCRAPER_DELAY_SECONDS`, `SCRAPER_TIMEOUT_SECONDS`, `MODEL_ARTIFACT_DIR`, `DIAGNOSTIC_ARTIFACT_DIR`, `RANDOM_STATE`, `TEST_SIZE`, `CV_FOLDS`, `BAYES_N_ITER`, and `MIN_TRAINING_ROWS`.
- [x] 10.3 Create `README.md` with human setup/usage docs: virtual environment setup, CLI commands, the leakage-safe feature boundary, and how to run the diagnostic experiment; keep `CLAUDE.md` as the separate Claude Code guidance file.
- [x] 10.4 Add `.gitignore` covering `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `models/`, `*.joblib`, and local logs.

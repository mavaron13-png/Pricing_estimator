## Why

The repo currently has only a bare `metrocuadrado_scraper.py` that extracts a fixed set of fields from Metrocuadrado bodega listings and upserts them into MongoDB. It has no `robots.txt` enforcement before fetching, no derived price-per-area target, and no machine learning pipeline. We need a compliant, spec-driven pipeline that turns these listings into a supervised dataset and a `precio_m2` (price per built area) regression model.

The critical risk is **target leakage**: `precio_m2` is defined as `mvalorventa / mareac`, so `mvalorventa` (sale price) is required to *construct* the label but must never be handed to the production model as an *input* feature — a model that "predicts" price per m² from the price itself is not predicting anything useful in the real scenario where the sale price is the unknown we want to estimate. This change formalizes that boundary in the spec so it cannot be silently reintroduced later.

## What Changes

- Add a `robots.txt` policy check (via `urllib.robotparser`) that every target URL must pass before it is fetched; no CAPTCHA, Incapsula/challenge, authentication, paywall, or private-API bypass is permitted.
- Extend the existing `metrocuadrado_scraper.py` (kept as the extraction base — same `initialResults` JSON strategy) to normalize `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`, `source_url`, `scraped_at` and persist them to MongoDB using `midinmueble` as the upsert/dedup key, with `created_at`/`updated_at` tracking.
- Add a feature-enrichment step that derives `precio_m2 = mvalorventa / mareac`, setting it to `null` (and excluding the record from supervised training) whenever `mvalorventa` or `mareac` is missing, zero, `null`, or non-numeric.
- Add a leakage-safe production ML pipeline (`scikit-learn` `Pipeline` + `ColumnTransformer`, `KNeighborsRegressor`) that predicts `precio_m2` from non-leakage attributes. **`mvalorventa` is excluded from the default production feature set** and is never required at prediction time. `mareac` remains usable as a feature even though it is also used to compute the target, since it does not by itself reveal `mvalorventa`.
- Add Bayesian hyperparameter optimization for the KNN model over `n_neighbors`, `weights`, `p`, `leaf_size`, and compatible distance metrics, with cross-validated preprocessing fit only on training folds.
- Add an explicitly opt-in **diagnostic** training mode that may include `mvalorventa` as a feature. Any run that does this **is labeled leakage-prone**, stores its metrics in a separate location, and can never overwrite the production model artifact.
- Add persistence of the production model artifact together with best hyperparameters, metrics, feature list, target definition, training timestamp, and dataset size.
- Add CLI commands: `scrape`, `enrich`, `train` (production), `diagnostic-train` (leakage-prone), `predict`.
- Add tests for `robots.txt` allow/disallow behavior, fixture-based parser extraction, MongoDB upsert behavior, `precio_m2` calculation and null-handling, the default pipeline excluding `mvalorventa`, diagnostic-pipeline leakage labeling, and training on synthetic data.
- Each scraping run SHALL persist run metadata: `run_id`, `started_at`, `finished_at`, `seed_url`, `robots_policy_source`, `robots_policy_hash`, `pages_attempted`, `pages_allowed`, `pages_skipped`, `listings_parsed`, `listings_upserted`, and `anti_bot_detected`.

## Capabilities

### New Capabilities
- `metrocuadrado-pipeline`: Compliant scraping of Metrocuadrado bodega listings, MongoDB persistence with `midinmueble` dedup, derived `precio_m2` target engineering, a leakage-safe KNN regression pipeline with Bayesian tuning, an explicitly-labeled diagnostic leakage experiment, CLI workflows, and automated tests.

### Modified Capabilities
_(none — `openspec/specs/` has no existing capabilities yet; this is the first capability in the project)_

## Impact

- **Affected code**: `metrocuadrado_scraper.py` is extended (robots check, richer persistence) rather than replaced; new modules for robots policy checking, feature engineering, ML training/prediction, CLI entry points, and tests.
- **New dependencies**: `scikit-learn`, `scikit-optimize` (Bayesian search), `pandas`/`numpy`, `joblib`, in addition to the existing `requests`, `beautifulsoup4`, `pymongo`, `python-dotenv`.
- **Data model**: MongoDB documents gain `precio_m2`, `created_at`, `updated_at`; a new local artifacts directory stores the production model, its metadata, and separately the diagnostic model's metrics.
- **No breaking changes** to external systems — this is a local CLI and MongoDB collection with no public interface.

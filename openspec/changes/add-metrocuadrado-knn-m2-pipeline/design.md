## Context

The repository currently contains only:

- `metrocuadrado_scraper.py` — fetches one search URL, extracts `initialResults.results` embedded in the Next.js HTML payload, normalizes `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`, `source_url`, `scraped_at`, and upserts into MongoDB by `midinmueble`. It has **no `robots.txt` check** before fetching.
- `robots.txt` — a local snapshot of `metrocuadrado.com`'s policy. It disallows `/detail/`, `/microsites/`, `/_Incapsula_Resource?`, and several other paths, but does not disallow the `/bodega/venta/usado/...` search path used here. The `/_Incapsula_Resource?` entry confirms the site runs Incapsula bot protection, which this project must never attempt to bypass.
- No dependency manifest, `.env.example`, README, or tests exist yet.

The business goal is to estimate `precio_m2` (price per built m²) for a bodega listing from its attributes. `precio_m2` is mathematically `mvalorventa / mareac`, so `mvalorventa` is required to *build the label* but must be invisible to the *production model*, because in the real prediction scenario the sale price is exactly what we don't know yet.

## Goals / Non-Goals

**Goals:**
- Gate every fetch behind a `robots.txt` policy check; never fetch a disallowed URL, and never work around CAPTCHA/Incapsula/auth/paywalls/private APIs.
- Reuse `metrocuadrado_scraper.py`'s JSON-extraction strategy as the parsing base (per explicit instruction), extending rather than rewriting it.
- Validate realistic numeric ranges for `mvalorventa`, `mareac`, `marea`, and `precio_m2`.
- Flag outliers instead of deleting them by default.
- Add optional training-time filtering using configurable quantile bounds.
- Evaluate a `log1p(precio_m2)` target transform using `TransformedTargetRegressor`.
- Persist listings idempotently in MongoDB keyed by `midinmueble`.
- Derive `precio_m2 = mvalorventa / mareac` safely, nulling it (and excluding the row from training) on any invalid `mvalorventa` or `mareac`.
- Train a leakage-safe `KNeighborsRegressor` pipeline with Bayesian-tuned hyperparameters that predicts `precio_m2` **without** `mvalorventa` as an input, and that never requires `mvalorventa` at prediction time.
- Offer a clearly separated, explicitly opt-in diagnostic pipeline that measures how much `mvalorventa` would leak into the target, labeled and stored apart from the production model.
- Persist reproducible artifacts: model, best hyperparameters, metrics, feature list, target definition, training timestamp, dataset size.

**Non-Goals:**
- Scraping any URL disallowed by `robots.txt`, including `/detail/` individual listing pages — all required fields are available from the `initialResults` payload on the permitted search/listing page itself.
- Any anti-bot evasion, CAPTCHA solving, session/auth bypass, or scraping of paywalled/private-API content.
- Generalizing beyond the `bodega`/venta/usado/Bogotá scope of the seed URL — multi-category/multi-city support is future work.
- Building a UI; this change is CLI + library only.

## Decisions

1. **Robots enforcement**: use Python's standard-library `urllib.robotparser.RobotFileParser`. Fetch the live `robots.txt` for the request's host at run time; if that fetch itself fails, fall back to the local `robots.txt` snapshot already in the repo so the crawler still has a policy to enforce rather than defaulting to "allow everything." Every full target URL is checked with `can_fetch(user_agent, url)` immediately before `fetch_html` is called; disallowed URLs are skipped and logged, never retried or bypassed.
   - *Alternative considered*: hand-rolled prefix matching against `Disallow:` lines. Rejected — `robotparser` is battle-tested and avoids subtle matching bugs (wildcards, `Allow` overrides, etc.).

2. **Extraction base**: keep `extract_initial_results`, `_balanced_json_from_index`, and `_decode_candidate` from `metrocuadrado_scraper.py` unchanged as the parsing core (per requirement 4). Add a `robots`-checking wrapper around `fetch_html` and broaden `normalize_property`/persistence rather than replacing the module. 

3. **`precio_m2` computed at enrichment time, not scrape time**: enrichment is a separate, idempotent, re-runnable step over already-stored documents. This lets the derivation logic evolve without re-scraping. Invalid inputs set `precio_m2 = null` in MongoDB (the record is kept for audit); training reads only documents where `precio_m2` is a valid number (`{"precio_m2": {"$type": "number"}}`-style filter), so invalid rows are excluded from supervised training without being deleted. MongoDB SHALL enforce uniqueness at the database level with a unique index on `midinmueble`, not only through application-level upsert logic.

4. **Leakage-safe pipeline construction**: a single `sklearn.pipeline.Pipeline` wraps a `ColumnTransformer` (`StandardScaler` on numeric columns such as `mareac`, `marea`; `OneHotEncoder` on categorical columns such as `categoria`) feeding a `KNeighborsRegressor`. Because the *entire* pipeline — preprocessing included — is what gets cross-validated/searched, scaling and encoding statistics are fit only on each training fold, never on validation/test data.

5. **Feature-set boundary is structural, not a runtime flag on the production path**: the production feature list is an explicit allowlist (e.g. `mareac`, `marea`, `categoria`) that simply never contains `mvalorventa`. There is no production CLI option that can add it. `mareac` stays in the allowlist even though it is also one of the two inputs to `precio_m2`, because `mareac` alone (area) does not reveal `mvalorventa` (price) — only the *ratio* is the leak, and only `mvalorventa` is the leaking factor.

6. **Bayesian optimization**: `skopt.BayesSearchCV` (scikit-optimize) searches `n_neighbors`, `weights` (`uniform`/`distance`), `p`, `leaf_size`, and `metric` under k-fold cross-validation, optimizing a negative-error regression score (MAE or RMSE, configurable). The search operates over the full leakage-safe pipeline object described in (4), so tuning never leaks either.

7. **Diagnostic leakage experiment isolation**: implemented as a distinct function/CLI command (`diagnostic-train`), not a flag on `train`. It reuses the same pipeline builder but adds `mvalorventa` to its feature allowlist, tags its run metadata with `leakage_experiment: true` and a human-readable warning, and writes its model/metrics to `DIAGNOSTIC_ARTIFACT_DIR` (distinct from the production `MODEL_ARTIFACT_DIR`) that the production `train`/`predict` commands never read from or write to. This makes it structurally impossible for a diagnostic run to overwrite the production artifact.

8. **Artifact persistence**: the sklearn pipeline is serialized with `joblib`; a JSON sidecar records best hyperparameters, metrics (MAE/RMSE/R²), the exact feature list used, the target definition (`precio_m2 = mvalorventa / mareac`, with a note on why `mvalorventa` is excluded from features), training timestamp (UTC ISO 8601), and dataset size (row count used for training/testing).

9. **Pagination policy**: the scraper SHALL paginate only by changing the permitted `from` query parameter on the same allowed search path. Pagination SHALL use configurable `SCRAPER_PAGE_SIZE`, `SCRAPER_MAX_PAGES`, and `SCRAPER_DELAY_SECONDS`. The crawler SHALL stop when a page returns no listings, when all listings are duplicates, when `SCRAPER_MAX_PAGES` is reached, or when robots/anti-bot checks fail. It SHALL NOT discover or crawl `/detail/` URLs.

10. **Run metadata storage**: scraping run metadata (`run_id`, `started_at`, `finished_at`, `seed_url`, `robots_policy_source`, `robots_policy_hash`, `pages_attempted`, `pages_allowed`, `pages_skipped`, `listings_parsed`, `listings_upserted`, `anti_bot_detected`) is persisted as one document per run into a dedicated MongoDB collection configured via `MONGO_RUNS_COLLECTION`, separate from the listings collection (`MONGO_COLLECTION`), so run-level observability never mixes with per-listing documents and can be queried/retained independently.

11. **ML training config consolidation**: all previously-scattered training knobs — `MIN_TRAINING_ROWS` (minimum dataset size before training is allowed), the dynamic upper bound on `n_neighbors` (never exceeds the smallest cross-validation fold size), and the search/evaluation settings `RANDOM_STATE`, `CV_FOLDS`, `TEST_SIZE`, and `BAYES_N_ITER` — are defined once as environment-overridable configuration and consumed identically by both the production `train` pipeline and the diagnostic `diagnostic-train` pipeline, so the two never drift into inconsistent evaluation methodology. The regression scoring metric (e.g. `neg_mean_absolute_error`) has a single code-level default shared by both pipelines; it is not a required environment variable.

12. **Scraper and artifact location config**: the scraper's target site and identity (`METRO_BASE_URL`, `METRO_SEARCH_URL`, `SCRAPER_USER_AGENT`, `SCRAPER_TIMEOUT_SECONDS`) and the model artifact locations (`MODEL_ARTIFACT_DIR` for production, `DIAGNOSTIC_ARTIFACT_DIR` for the leakage-prone experiment) are environment-configurable rather than hardcoded, so the seed URL, request identity, and artifact storage location can change per environment (e.g. local vs. CI) without code edits, while the production/diagnostic artifact separation from decision 7 remains structural.

## Risks / Trade-offs

- [Risk] Metrocuadrado's Next.js payload shape changes and breaks `extract_initial_results` → *Mitigation*: fixture-based parser tests catch regressions; parse failures are logged and skipped per-listing rather than crashing the whole run.
- [Risk] Small or narrowly-scoped dataset (one neighborhood/category) limits KNN generalization → *Mitigation*: dataset size is always recorded in the persisted metadata so downstream consumers can judge confidence; not otherwise solved by this change.
- [Risk] Live `robots.txt` fetch could be transiently unavailable → *Mitigation*: fall back to the local snapshot already committed in the repo; both paths still enforce disallow rules before any data fetch, so "policy unreachable" never means "allow by default." If neither live robots.txt nor the local snapshot can be loaded, the crawler SHALL fail closed and perform no scraping.
- [Risk] A future contributor adds `mvalorventa` back into the production feature list by mistake → *Mitigation*: the production allowlist is the single source of truth and is unit-tested to assert `mvalorventa` is absent; the only code path that can add it is the separately-labeled diagnostic command, which cannot write to the production artifact path.
- [Trade-off] Using `urllib.robotparser` is stricter than a permissive matcher and may skip borderline URLs; acceptable given the explicit compliance requirement to never guess in favor of fetching.

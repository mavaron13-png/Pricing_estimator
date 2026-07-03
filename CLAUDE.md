# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

This repo is pre-implementation. It currently contains only:
- `metrocuadrado_scraper.py` — a standalone scraper/persistence script (no robots.txt enforcement yet).
- `robots.txt` — a local snapshot of `metrocuadrado.com`'s robots policy, used as a compliance reference/fallback.
- `openspec/` — the spec-driven design for the full pipeline (scraping → MongoDB → leakage-safe ML), not yet implemented.
- `.env.example`, `.gitignore`, `README.md` — scaffolding for the target project (see README for human-facing setup/usage docs; this file stays focused on Claude Code guidance and is not a duplicate of it).

There is no dependency manifest (`requirements.txt`/`pyproject.toml`) or test suite yet — these are tracked as tasks in the open OpenSpec change below. Do not invent build/lint/test commands; check `openspec/changes/*/tasks.md` for what's planned before assuming tooling exists.

To run the existing scraper manually: `pip install requests beautifulsoup4 pymongo python-dotenv && python metrocuadrado_scraper.py` (reads `MONGO_URI`, `MONGO_DB`, `MONGO_COLLECTION` from env/`.env`, defaults to `mongodb://localhost:27017` / `metrocuadrado` / `inmuebles`). The target pipeline's full config surface (post-implementation) is documented in `.env.example` — notably `MONGO_RUNS_COLLECTION` (per-run scraping metadata, separate from the listings collection), `SCRAPER_PAGE_SIZE`/`SCRAPER_MAX_PAGES`/`SCRAPER_DELAY_SECONDS` (pagination), `MODEL_ARTIFACT_DIR`/`DIAGNOSTIC_ARTIFACT_DIR` (production vs. diagnostic model storage, must stay structurally distinct), and `RANDOM_STATE`/`TEST_SIZE`/`CV_FOLDS`/`BAYES_N_ITER`/`MIN_TRAINING_ROWS` (training, shared identically by `train` and `diagnostic-train`).

## Spec-driven development (OpenSpec)

This project uses [OpenSpec](https://github.com/Fission-AI/OpenSpec) for spec-driven development, schema `spec-driven` (proposal → specs → design → tasks). **Read `openspec/changes/add-metrocuadrado-knn-m2-pipeline/` before implementing anything** — it is the authoritative design doc for the target architecture (robots compliance layer, MongoDB schema, `precio_m2` feature engineering, leakage-safe KNN pipeline, diagnostic pipeline, CLI, tests). Do not duplicate that content here; treat it as the source of truth and keep it in sync with the code as the change is implemented.

Key commands:
- `openspec validate <change-name> --strict` — validate a change's delta spec(s) before/while implementing. Must pass before writing code for that change.
- `openspec status --change <change-name>` — check which artifacts (proposal/design/specs/tasks) exist for a change.
- `openspec show <change-name> --json --deltas-only` — inspect parsed requirement deltas.
- `openspec list` / `openspec list --specs` — list active changes / accepted specs.
- Slash commands `/opsx:propose`, `/opsx:apply`, `/opsx:archive`, `/opsx:sync`, `/opsx:explore` drive the OpenSpec workflow end-to-end (see `.claude/commands/opsx/`).

Spec file format rules (enforced by `--strict`): delta sections use `## ADDED/MODIFIED/REMOVED/RENAMED Requirements`; each requirement is `### Requirement: <name>` with body text containing `SHALL`/`MUST`; each requirement needs at least one `#### Scenario:` block (exactly 4 hashtags) with `- **WHEN** / **THEN**` bullets.

Once a change is fully implemented, archive it with `/opsx:archive` (or `openspec archive <change-name>`) to fold its delta into `openspec/specs/<capability>/spec.md`, the accepted-specs baseline for the project.

## Critical domain rule: target leakage

`precio_m2` (the ML regression target) is defined as `precio_m2 = mvalorventa / mareac`. This means:
- Both `mvalorventa` (sale price) and `mareac` (constructed area) are required to *build* the target.
- `mvalorventa` must **never** be a production model input feature — a model given the price to predict price-per-area is not predicting anything real-world usable (the sale price is the unknown at prediction time).
- `mareac` **is** allowed as a production feature (it doesn't by itself reveal `mvalorventa`).
- If `mareac` or `mvalorventa` is missing, zero, `null`, or non-numeric, `precio_m2` must be set to `null` and that row excluded from training — never dropped from storage, never coerced to a fallback number.
- Any experiment that *does* include `mvalorventa` as a feature (to measure leakage) must go through a separate, explicitly opt-in diagnostic path, be labeled leakage-prone, write metrics to a separate location, and never overwrite the production model artifact.

This boundary is enforced structurally (a feature allowlist that never contains `mvalorventa`), not by a runtime flag on the production training path — see `openspec/changes/add-metrocuadrado-knn-m2-pipeline/design.md` decisions 5–7 for the reasoning.

## Critical domain rule: scraping compliance

Every fetch must be checked against `robots.txt` (live-fetched, falling back to the local `robots.txt` snapshot if unreachable) *before* the request is made. `robots.txt` here confirms the site runs Incapsula bot protection (`Disallow: /_Incapsula_Resource?`) and disallows `/detail/` (individual listing pages). The pipeline is designed to work entirely from the `initialResults` JSON embedded in permitted search/listing pages, so detail pages are never needed. No CAPTCHA solving, header spoofing beyond a transparent user agent, proxy rotation, auth bypass, or paywall bypass is permitted — if an anti-bot challenge is detected, stop collection for that URL rather than working around it.

## Scraper architecture (`metrocuadrado_scraper.py`)

The scraper extracts data from `metrocuadrado.com`'s Next.js/RSC HTML payload rather than an HTML DOM: results live in a JSON blob under an `initialResults` key inside `<script>` tags. Key functions:
- `_balanced_json_from_index` — brace-balanced JSON extraction (handles escaped strings) starting at a given `{`.
- `_decode_candidate` — unescapes HTML entities and `unicode_escape` sequences before regex/JSON parsing.
- `extract_initial_results` — locates `"initialResults": {...}` (or the unquoted JS-object variant) in the concatenated script text + raw HTML, extracts the balanced JSON, and returns `results[]`.
- `normalize_property` — maps a raw result to the 8 tracked fields (`title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`, `source_url`, `scraped_at`).
- `upsert_properties` — bulk `UpdateOne` upserts keyed on `midinmueble`; records without a `midinmueble` are silently skipped.

This extraction strategy is the required base for the pipeline being built in the OpenSpec change (see "Listing data extraction" requirement) — extend it, don't replace it.

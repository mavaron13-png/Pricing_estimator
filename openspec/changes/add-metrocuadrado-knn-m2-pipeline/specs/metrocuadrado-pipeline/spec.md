## ADDED Requirements

### Requirement: Compliant Metrocuadrado scraping
The system SHALL collect property listing data from `metrocuadrado.com` only when the target URL is allowed by the local or freshly fetched `robots.txt` policy, and SHALL fetch the page without bypassing access controls, anti-bot mechanisms, authentication, CAPTCHAs, paywalls, or hidden protected APIs.

#### Scenario: robots.txt allows target URL
- **WHEN** the crawler evaluates a configured `searchUrl` such as `/bodega/venta/usado/bogota/jorge-eliecer-gaitan/?search=save&from=0` against the loaded `robots.txt`
- **THEN** it SHALL call a robots policy checker before requesting the page
- **AND** it SHALL proceed only if the URL is allowed for the configured user agent.

#### Scenario: robots.txt disallows target URL
- **WHEN** the crawler evaluates a target URL that matches a disallowed rule (for example a path under `/detail/`)
- **THEN** it SHALL skip the URL and log the skip reason
- **AND** it SHALL NOT request, parse, retry, or bypass the blocked URL.

#### Scenario: anti-bot or access control appears
- **WHEN** a permitted request returns a CAPTCHA, an Incapsula/challenge page, a blocked status code, or another abnormal bot-detection response
- **THEN** the system SHALL stop collection for that URL
- **AND** it SHALL NOT attempt evasion, header spoofing beyond a transparent user agent, proxy rotation, CAPTCHA solving, or browser automation intended to bypass protection.

---

### Requirement: Controlled pagination
The system SHALL paginate only by changing the permitted `from` query parameter on the same allowed search path.

#### Scenario: pagination proceeds safely
- **WHEN** the scraper runs with pagination enabled
- **THEN** it SHALL use configured `SCRAPER_PAGE_SIZE`, `SCRAPER_MAX_PAGES`, and `SCRAPER_DELAY_SECONDS`
- **AND** it SHALL stop when a page returns no listings, all listings are duplicates, `SCRAPER_MAX_PAGES` is reached, or robots/anti-bot checks fail
- **AND** it SHALL NOT discover or crawl `/detail/` URLs.

---

### Requirement: Scraping run metadata
The system SHALL persist metadata for every scraping run as one document per run in the collection configured by `MONGO_RUNS_COLLECTION`, separate from the listings collection.

#### Scenario: scraping run completes
- **WHEN** a scrape command finishes
- **THEN** the system SHALL persist `run_id`, `started_at`, `finished_at`, `seed_url`, `robots_policy_source`, `robots_policy_hash`, `pages_attempted`, `pages_allowed`, `pages_skipped`, `listings_parsed`, `listings_upserted`, and `anti_bot_detected` into `MONGO_RUNS_COLLECTION`.

---

### Requirement: Listing data extraction
The system SHALL extract and normalize property listing records from permitted Metrocuadrado sources, using `metrocuadrado_scraper.py`'s `initialResults` JSON extraction as the parsing base. The required fields are `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, `categoria`, `source_url`, and `scraped_at`.

#### Scenario: valid listing found
- **WHEN** the parser processes a permitted page containing listing results
- **THEN** it SHALL extract all available required fields, normalize numeric fields into numeric types, preserve the original `source_url`, and assign a UTC `scraped_at` timestamp.

#### Scenario: missing or malformed field
- **WHEN** the parser processes a listing with missing or malformed values
- **THEN** it SHALL store the valid fields, set invalid numeric fields to `null`, and log a parsing warning without crashing the overall scraping run.

---

### Requirement: MongoDB persistence
The system SHALL persist normalized listing records into MongoDB using `midinmueble` as the primary deduplication key.

#### Scenario: new listing
- **WHEN** the persistence layer writes a parsed listing whose `midinmueble` does not yet exist in MongoDB
- **THEN** it SHALL insert the document with `created_at` and `updated_at` set.

#### Scenario: existing listing
- **WHEN** the persistence layer writes a parsed listing whose `midinmueble` already exists in MongoDB
- **THEN** it SHALL update the mutable fields, preserve the original `created_at`, and refresh `updated_at`.

#### Scenario: missing dedup key
- **WHEN** a parsed record has a missing or empty `midinmueble`
- **THEN** the persistence layer SHALL skip writing that record rather than inserting it without a deduplication key.

---

### Requirement: precio_m2 target engineering
The system SHALL create a derived supervised-learning target named `precio_m2`, computed as `precio_m2 = mvalorventa / mareac`. Both `mvalorventa` and `mareac` are REQUIRED inputs to construct this target; `mareac` MAY also be used as a production model feature, but `mvalorventa` is target-construction-only (see "Leakage-safe training dataset").

#### Scenario: valid sale price and constructed area
- **WHEN** the feature pipeline processes a listing with a positive numeric `mvalorventa` and a positive numeric `mareac`
- **THEN** it SHALL calculate `precio_m2 = mvalorventa / mareac` and store the value in MongoDB.

#### Scenario: invalid constructed area
- **WHEN** the feature pipeline processes a listing whose `mareac` is zero, `null`, missing, or non-numeric
- **THEN** it SHALL set `precio_m2` to `null` and exclude that record from supervised model training.

#### Scenario: invalid sale price
- **WHEN** the feature pipeline processes a listing whose `mvalorventa` is zero, `null`, missing, or non-numeric
- **THEN** it SHALL set `precio_m2` to `null` and exclude that record from supervised model training.

---

### Requirement: Numeric validation, outlier flagging, and target transform
The system SHALL validate `mvalorventa`, `mareac`, `marea`, and `precio_m2` against configured realistic numeric ranges, SHALL flag out-of-range or statistically extreme values as outliers without deleting them, SHALL support optional quantile-based filtering of training data, and SHALL support an optional `log1p(precio_m2)` target transform for model training.

#### Scenario: numeric range validation
- **WHEN** the feature pipeline processes a listing's `mvalorventa`, `mareac`, `marea`, or `precio_m2`
- **THEN** it SHALL validate the value against configured realistic numeric ranges
- **AND** it SHALL record an outlier flag on the document when a value is missing a realistic range or is a statistical extreme, instead of discarding the record.

#### Scenario: outliers included by default
- **WHEN** a stored listing is flagged as an outlier
- **THEN** it SHALL remain in MongoDB and SHALL still be included in the default training dataset unless quantile filtering is explicitly enabled.

#### Scenario: optional quantile filtering
- **WHEN** the user enables quantile-based filtering with configured lower and upper quantile bounds for the training data loader
- **THEN** it SHALL exclude rows whose `precio_m2` falls outside the configured quantile bounds from that training run only, without modifying the stored MongoDB documents.

#### Scenario: optional log1p target transform
- **WHEN** the user enables the `log1p` target transform for a training run
- **THEN** the training pipeline SHALL wrap the regressor with a `log1p`/`expm1` target transform (e.g. `TransformedTargetRegressor`)
- **AND** it SHALL record whether the transform was used in the persisted model metadata.

---

### Requirement: Leakage-safe training dataset
The system SHALL build a clean training dataset from MongoDB to predict `precio_m2` while avoiding target leakage. Because `precio_m2` is mathematically derived from `mvalorventa / mareac`, the training pipeline SHALL treat `mvalorventa` as a target-construction field, not as a default predictive feature, and the production model SHALL NOT require `mvalorventa` at prediction time.

#### Scenario: training dataset generation
- **WHEN** the training pipeline runs against stored property listings
- **THEN** it SHALL load only listings with a valid numeric `precio_m2`, remove duplicate `midinmueble` records, split data into train and test sets, and fit all preprocessing only on the training data.

#### Scenario: default non-leakage feature set
- **WHEN** the default ML pipeline prepares features from listings with numeric and categorical fields
- **THEN** it SHALL exclude `mvalorventa` from the model features, allow `mareac` and `marea` as numeric features, encode categorical fields such as `categoria`, and document the selected feature set together with the reason `mvalorventa` is excluded.

#### Scenario: diagnostic leakage experiment
- **WHEN** a user explicitly enables the diagnostic experiment and the model pipeline includes `mvalorventa` as a feature
- **THEN** the experiment SHALL be labeled as leakage-prone, SHALL NOT be used as or overwrite the production model, and its metrics SHALL be stored separately from the default non-leakage model's metrics.

---

### Requirement: KNN regression model
The system SHALL train a `KNeighborsRegressor` model to predict `precio_m2`.

#### Scenario: model pipeline creation
- **WHEN** the model pipeline is built from a valid training dataset
- **THEN** it SHALL include preprocessing and KNN regression in a single scikit-learn pipeline, fit preprocessing only inside the training folds, scale numeric features, and encode categorical features.

#### Scenario: model evaluation
- **WHEN** evaluation runs on the holdout test set for a trained model
- **THEN** the system SHALL report MAE, RMSE, and R2, and SHALL save these metrics with the model artifact.

---

### Requirement: Bayesian optimization for KNN
The system SHALL optimize the `KNeighborsRegressor` model using Bayesian search over `n_neighbors`, `weights`, `p`, `leaf_size`, and compatible distance metric options.

#### Scenario: hyperparameter search
- **WHEN** the optimization pipeline runs on a prepared training dataset
- **THEN** it SHALL tune `n_neighbors`, `weights`, `p`, `leaf_size`, and compatible distance metric options using cross-validation, optimizing a regression metric such as negative MAE or negative RMSE.

#### Scenario: best model selection
- **WHEN** Bayesian optimization trials complete
- **THEN** the system SHALL persist the best non-leakage production model, along with its metrics, best hyperparameters, feature list, training timestamp, dataset size, and target definition.

---

### Requirement: Reproducible CLI workflow
The system SHALL expose command-line workflows for scraping, feature generation, production model training, diagnostic leakage-prone training, and prediction.

#### Scenario: scrape command
- **WHEN** the user runs the scrape command
- **THEN** the system SHALL read configuration from environment variables or a `.env` file, scrape only robots-permitted URLs, and write parsed records to MongoDB.

#### Scenario: scrape dry-run command
- **WHEN** the user runs `scrape --dry-run`
- **THEN** the system SHALL check robots policy, fetch only permitted pages, parse listings, print summary counts, and SHALL NOT write to MongoDB.

#### Scenario: scrape no-fetch command
- **WHEN** the user runs `scrape --no-fetch`
- **THEN** the system SHALL validate configuration and evaluate robots policy for the configured seed URL, print the resulting allow/disallow decision, and SHALL NOT request any listing page.

#### Scenario: enrich command
- **WHEN** the user runs the enrichment command
- **THEN** the system SHALL calculate `precio_m2` per the target-engineering rules and update MongoDB records safely.

#### Scenario: train command
- **WHEN** the user runs the train command
- **THEN** the system SHALL load data from MongoDB, run leakage-safe preprocessing, Bayesian optimization, evaluation, and model persistence, and SHALL exclude `mvalorventa` from the default production training features.

#### Scenario: diagnostic-train command
- **WHEN** the user runs the diagnostic training command
- **THEN** the system MAY include `mvalorventa` as a feature, SHALL label the experiment as leakage-prone, and SHALL NOT overwrite the production model artifact.

#### Scenario: predict command
- **WHEN** the user provides new property features to the predict command
- **THEN** the system SHALL load the persisted production model, return a predicted `precio_m2`, and SHALL NOT require `mvalorventa` as an input feature.

#### Scenario: predict command returns estimated sale value
- **WHEN** the user provides `mareac` to the predict command
- **THEN** the system SHALL return both `predicted_precio_m2` and `estimated_mvalorventa = predicted_precio_m2 * mareac`.

#### Scenario: import-json command
- **WHEN** the user runs `import-json --file <path>` with a path to a JSON file containing an array of listing records
- **THEN** the system SHALL validate that each record has `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, and `categoria`, skipping and logging any record that fails validation
- **AND** it SHALL compute `precio_m2` for records that don't already provide a valid one, using the same rules as the `precio_m2` target engineering requirement
- **AND** it SHALL upsert valid records into MongoDB using `midinmueble` as the dedup key and create the same indexes as the persistence layer
- **AND** it SHALL print a JSON summary containing `matched`, `modified`, `upserted`, `total_input`, `db`, and `collection`
- **AND** it SHALL perform the import entirely through the MongoDB driver, without requiring the `mongoimport` binary.

---

### Requirement: Project safety and observability
The system SHALL include structured logging, typed configuration, validation, and automated tests covering scraping, parsing, database writes, feature engineering, and model training.

#### Scenario: robots policy test
- **WHEN** robots policy tests run against allowed and disallowed sample URLs
- **THEN** they SHALL verify that disallowed URLs are skipped before any fetch is attempted.

#### Scenario: scraper parser test
- **WHEN** parser tests run against a saved HTML/JSON fixture
- **THEN** they SHALL validate extraction of `title`, `midinmueble`, `mvalorventa`, `marea`, `mareac`, and `categoria`.

#### Scenario: MongoDB upsert test
- **WHEN** persistence tests run against duplicate listings sharing the same `midinmueble`
- **THEN** they SHALL verify that the document is updated rather than duplicated.

#### Scenario: precio_m2 test
- **WHEN** feature engineering tests run against listings with valid and invalid `mvalorventa` and `mareac`
- **THEN** they SHALL verify correct `precio_m2` calculation and `null` handling.

#### Scenario: default ML pipeline test
- **WHEN** model pipeline tests run against a small synthetic dataset
- **THEN** the default training pipeline SHALL exclude `mvalorventa`, SHALL train without leakage, and SHALL produce numeric predictions.

#### Scenario: diagnostic pipeline test
- **WHEN** diagnostic pipeline tests run against the same synthetic dataset with `mvalorventa` enabled
- **THEN** they SHALL verify the run is labeled leakage-prone and its artifact is stored separately from the production model path.

#### Scenario: configuration failure
- **WHEN** the application starts without required MongoDB configuration
- **THEN** it SHALL fail with a clear error message.

#### Scenario: import-json test
- **WHEN** import-json tests run against a valid JSON array, a duplicate `midinmueble`, a record with a missing `midinmueble`, and a record missing `precio_m2`
- **THEN** they SHALL verify valid records are upserted, duplicates update rather than duplicate, records with a missing/empty `midinmueble` are skipped, and `precio_m2` is computed when absent from the input.

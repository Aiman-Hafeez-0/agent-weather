# AgentWeather – Project Context

Permanent context for this repository. Read before making changes.

## Overview

- **What:** Internship project (10Pearls SHINE Cohort 10). **Deadline: Dec 28, 2026.**
- **Goal:** Forecast 6 weather / air-quality metrics **24 hours ahead** for Karachi.
  - Latitude `24.8607`, longitude `67.0011`, timezone `Asia/Karachi`.
  - Designed so more cities can be added later **via config only** (no code changes).
- **Dev environment:** Windows, PowerShell, Python 3.11, virtual env in `.venv`.

## Forecast targets

| Metric | Unit / form |
|---|---|
| AQI | US AQI |
| Temperature | °C |
| Precipitation | mm + rain probability |
| Humidity | % |
| UV index | index |
| Wind | speed (km/h) and direction (degrees) |

## Architecture

```
APIs
 -> hourly ingestion / feature pipeline
 -> Hopsworks Feature Store (free tier, 1 project)
 -> daily training pipeline
 -> Hopsworks Model Registry
 -> LangGraph agent graph (Forecast, Alert, Weather Report, Drift agents; one shared state)
 -> Streamlit dashboard (Streamlit Community Cloud)
```

- **GitHub Actions:** ingestion runs hourly; training runs daily and when drift is detected.
- **Repo is public.** Secrets live only in `.env` locally and in GitHub Secrets in CI. Never commit secrets.

## Decisions (do not change without asking)

### Data sources
- **Open-Meteo is primary.**
  - Weather, past dates: Historical Forecast API — `https://historical-forecast-api.open-meteo.com/v1/forecast`
  - Weather, last ~5 days: Forecast API — `https://api.open-meteo.com/v1/forecast`
  - Using these two means backfill and live data come from the same models.
  - Air quality + UV: Air Quality API — `https://air-quality-api.open-meteo.com/v1/air-quality`. Provides `us_aqi` directly (CAMS model data, not ground stations).
- **Secondary:** OpenWeather Air Pollution history API (pollutants in µg/m³, its own 1–5 AQI scale).
- **Do NOT** use live-only sources (e.g. AQICN) as features — avoids training/serving skew.

### Storage and schema
- All timestamps stored in **UTC**; one row per city per hour.
- Primary key: `(city, timestamp)`.
- Column prefixes: `om_` = Open-Meteo, `owm_` = OpenWeather.

### Merging
- Source priority: Open-Meteo values are primary.
- OpenWeather values are kept as separate feature columns **and** used to fill gaps in the equivalent Open-Meteo column.

### Imputation (must be causal — never use future values)
1. Forward-fill gaps of up to 3 hours.
2. Fill from the secondary source.
3. Use the same hour on previous days, up to 7 days back.

Flag imputed target values in `<col>_imputed` columns. **Never train on imputed targets.**

### Modelling
- One model per metric for baseline / statistical / classical models; the LSTM may be a single multi-output network.
- Models:
  - Naive persistence baseline (value 24h ago)
  - SARIMAX (seasonal period 24, recent window)
  - Ridge
  - LightGBM
  - Small LSTM
- **Time-based splits only.**
- Metrics: RMSE, MAE, R².
- A new model replaces the registry model **only if its validation score is better**.
- Target-specific handling:
  - Precipitation = rain classifier (rain probability) + amount regressor.
  - Wind direction predicted as sin/cos components.
  - UV forced to 0 at night.

### Alert rules (fixed, configurable thresholds)

| Metric | Thresholds |
|---|---|
| US AQI | > 100 / > 150 / > 200 |
| Heat index | ≥ 32 / ≥ 41 / ≥ 54 °C |
| Cold | < 10 / < 5 °C |
| 24h rain | ≥ 10 / ≥ 35 / ≥ 65 mm |
| UV | ≥ 6 / ≥ 8 / ≥ 11 |
| Wind | ≥ 40 / ≥ 62 / ≥ 75 km/h |

### LLM usage
- Fallback chain: **Groq -> Gemini -> Jinja template**.
- Retries with backoff, and timeouts.
- Call LLMs **only** when an alert rule fires, plus once daily for the report.
- Log every call (prompt, response, latency, status) to the agent call log.

### Drift
- **Data drift:** PSI per key feature (warn at 0.1, act at 0.25) plus KS test, comparing the last 7 days of live data vs the last 30 days of training data.
- **Model drift:** rolling 72h MAE / validation MAE > 1.5 for 2 consecutive checks.
- At most **one drift-triggered retrain per 24h**.

### Logs (stored in Hopsworks)
- Forecast ledger
- Agent call log (failed calls serve as the failure log)
- Drift log

## Code standards

- All tunable values live in `config.yaml` — never hard-coded. Secrets come from `.env` via `python-dotenv`.
- Type hints, docstrings, the `logging` module (no `print` in library code), small functions.
- One shared ingestion function is used by both backfill and the hourly job.
- All HTTP calls go through one `requests` session with retries (`urllib3` `Retry` on 429/5xx) and timeouts.
- Tests use pytest in `tests/`. **Never make real API calls in tests** — mock them.
- Commands must work in Windows PowerShell.
- Don't add libraries that aren't needed for the current task.
- The `hopsworks` client version must match the Hopsworks backend **minor** version (currently **5.2**, pinned as `hopsworks[python]==5.2.*`). After any Hopsworks upgrade, check the version warning printed on login and re-pin.
- On Windows, the `python` extra skips `hops-deltalake` (Linux/macOS-arm64 only), so `deltalake==1.4.0` is pinned for Windows in `requirements.txt`; never install both on the same machine.

## Repo layout

```
config.yaml          # all tunable values
requirements.txt
.env.example         # template for secrets (real .env is never committed)
src/
  common/            # config, http, logging, hopsworks client
  ingestion/
  features/          # feature engineering, validation
  pipelines/         # runnable pipelines (feature pipeline: backfill / hourly)
  training/
  agents/
  drift/
notebooks/           # EDA
app/                 # Streamlit dashboard
tests/
scripts/             # manual helper scripts (e.g. check_sources.py; real API calls)
.github/workflows/
```

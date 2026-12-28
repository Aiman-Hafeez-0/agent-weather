# AgentWeather

[![Feature pipeline (hourly)](https://github.com/Aiman-Hafeez-0/agent-weather/actions/workflows/feature_pipeline.yml/badge.svg)](https://github.com/Aiman-Hafeez-0/agent-weather/actions/workflows/feature_pipeline.yml)

Forecasts six weather and air-quality metrics for Karachi **24 hours ahead**: US AQI, temperature, precipitation (amount + rain probability), humidity, UV index and wind (speed + direction).

Pipeline: Open-Meteo / OpenWeather APIs → hourly feature pipeline → Hopsworks Feature Store → daily training → Hopsworks Model Registry → LangGraph agents (forecast, alerts, report, drift) → Streamlit dashboard. Scheduled with GitHub Actions.

Internship project, 10Pearls SHINE Cohort 10.

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in your API keys
```

Run tests:

```powershell
python -m pytest
```

## Configuration

- `config.yaml` — cities, API variables, backfill, imputation, targets, HTTP and paths. Add a city here; no code changes needed.
- `.env` — API keys (see `.env.example`). Never committed.

## Known issues

- **Writing to Hopsworks from a local Windows machine fails.** `hdfs-native` aborts the insert with
  `IOError 10053: connection aborted by the software in your host machine`; reads work.
  So **all Hopsworks writes run in GitHub Actions** (e.g. *Actions → Backfill → Run workflow*, which runs
  `python -m src.pipelines.feature_pipeline --mode backfill --source api`). The local machine is
  used for development, reads and training only. CI needs the repository secrets
  `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` and `OPENWEATHER_API_KEY`.

# Algo-Energy-Trading

> **Algorithmic trading infrastructure for renewable energy markets.**
> Site-specific machine learning forecasting, decorrelated ensemble signals, and probabilistic execution — built for wind and solar energy trading desks.

[![CI](https://github.com/nunoedgar-invest/Algo-Energy-Trading/actions/workflows/ci.yml/badge.svg)](https://github.com/nunoedgar-invest/Algo-Energy-Trading/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Problem

Wind and solar energy traders must submit production bids to electricity markets hours or days in advance. They rely on **NWP (Numerical Weather Prediction)** models — physics-based atmospheric simulations run by meteorological agencies — to forecast how much power their wind farms will produce. The four most widely used NWP models are:

- **ECMWF** (European Centre for Medium-Range Weather Forecasts) — the industry gold standard, operated from Reading, UK
- **GFS** (Global Forecast System) — operated by NOAA, the US weather agency, free and publicly available
- **ICON** (Icosahedral Nonhydrostatic model) — operated by DWD, the German weather service
- **AROME** (Application of Research to Operations at Mesoscale) — very high-resolution short-range model operated by Météo-France

This creates two compounding problems:

1. **NWP correlation risk.** All global weather models share similar blind spots — when one fails to predict a weather event, they all tend to fail together. Every trader in the market is wrong simultaneously, driving large imbalance penalties. In Switzerland alone this penalty pool exceeds CHF 11.7 Bn/yr.

2. **Black-box trust.** Existing ML forecast products provide no transparency on *when* or *why* to trust them. Without interpretability, accuracy gains don't translate to P&L because traders override signals at the wrong moments.

This project addresses both by building a modular, production-grade algorithmic trading stack grounded in **decorrelation** (making forecasts structurally independent from NWP models) and **interpretability** (telling traders exactly why the model is confident or not) — not raw accuracy alone.

---

## Modules

| Module | Status | Description |
|--------|--------|-------------|
| `dee` — Decorrelated Ensemble Engine | 🚧 In progress | Site-specific ML forecasting decorrelated from NWP global models |
| `bid` — Probabilistic Bid Optimizer | 📋 Planned | Translates forecast distributions into optimal market bids |
| `trust` — Interpretable Trust Scorer | 📋 Planned | SHAP-based real-time signal on when and why to trust a forecast |
| `rebal` — Intraday Rebalancing Agent | 📋 Planned | Streaming re-optimisation of open positions as observations arrive |

### DEE (Decorrelated Ensemble Engine) architecture

The DEE is the core forecasting module. It combines multiple data sources and ML models to produce wind power forecasts that are deliberately *uncorrelated* with the ECMWF NWP baseline — so when the global models are wrong, the DEE has an independent view.

```
NWP models (ECMWF · GFS · ICON · AROME)
SCADA feed · satellite imagery · wind masts
          │
          ▼
   Feature engineering
   (NWP residuals · local atmospheric · temporal · ramp flags)
          │
     ┌────┴──────────────────────┐
     │  XGBoost  LSTM   GP       │  ← base models (structurally independent)
     └────┬──────────────────────┘
          │
   Decorrelation stacker
   min RMSE  s.t.  ρ(ŷ, ŷ_ECMWF) ≤ 0.5
          │
   Conformal intervals (P10 · P50 · P90)
   Correlation monitor · Trust score
          │
          ▼
     Forecast output  →  Bid optimizer
```

---

## Quick start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- `eccodes` system library for GRIB file decoding (GRIB is the standard binary format used by meteorological agencies to distribute NWP forecast data):
  - macOS: `brew install eccodes`
  - Ubuntu: `sudo apt-get install libeccodes-dev`

### Install

```bash
git clone https://github.com/nunoedgar-invest/Algo-Energy-Trading.git
cd Algo-Energy-Trading

# with uv (recommended)
uv sync --all-extras

# or with pip
pip install -e ".[dev]"
```

### Configure credentials

```bash
cp configs/sites_example.yaml configs/sites_production.yaml
# edit configs/sites_production.yaml — never commit this file
```

ECMWF API key goes in `~/.ecmwfapirc`:
```json
{
  "url": "https://api.ecmwf.int/v1",
  "key": "<your_key>",
  "email": "<your_email>"
}
```

Météo-France API key:
```bash
export MF_API_KEY=<your_key>
```

### Run the NWP ingestion pipeline

```bash
python -m dee.ingestion.nwp_ingestion \
  --run-time 2025-04-01T00:00:00Z \
  --out-dir data/nwp_raw
```

### Run tests

```bash
make test
```

### Lint and type-check

```bash
make lint
```

---

## Project structure

```
Algo-Energy-Trading/
├── .github/
│   ├── workflows/
│   │   ├── ci.yml          # lint, type-check, test on every push/PR
│   │   └── cd.yml          # build and publish on version tag
│   └── ISSUE_TEMPLATE/
├── .devcontainer/
│   └── devcontainer.json   # VS Code / GitHub Codespaces config
├── src/
│   └── dee/
│       ├── ingestion/       # NWP fetch, quality control, normalisation
│       ├── features/        # Feature engineering (residuals, ramps, etc.)
│       ├── models/          # XGBoost, LSTM, GP base models + stacker
│       ├── execution/       # Bid optimizer and intraday rebalancing agent
│       ├── output/          # Conformal intervals, trust scorer, delivery
│       └── utils/           # Shared helpers (logging, config, types)
├── tests/                   # Mirrors src/ structure
├── docs/                    # Architecture docs, API reference
├── notebooks/               # Exploratory analysis (never used in prod)
├── configs/                 # Site configs, model hyperparameters
├── scripts/                 # One-off utility scripts
├── pyproject.toml
├── Makefile
└── README.md
```

---

## Development

### Pre-commit hooks

```bash
pre-commit install
pre-commit run --all-files   # run manually
```

Hooks enforce: ruff (lint + format), mypy (type checking), detect-secrets (credential scanning).

### Makefile targets

```bash
make install     # install all dependencies
make test        # run pytest
make lint        # ruff + mypy
make format      # ruff format --fix
make clean       # remove build artefacts and __pycache__
make docs        # build MkDocs site locally
```

### Branching strategy

| Branch | Purpose |
|--------|---------|
| `main` | Production-ready code. Protected. Requires PR + CI green + 1 review. |
| `dev` | Integration branch. All feature branches merge here first. |
| `feat/<n>` | Feature development. Branch from `dev`. |
| `fix/<n>` | Bug fixes. Branch from `main` for hotfixes, `dev` otherwise. |
| `chore/<n>` | Dependency updates, CI changes, refactoring. |

### Commit convention

This project follows [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(dee): add ICON-EU ingestion with bz2 decompression
fix(ingestion): handle missing AROME horizons gracefully
chore(deps): bump xarray to 2024.6
docs(readme): add quick start section
test(ingestion): add waterfall trigger unit tests
```

---

## Data policy

- Raw NWP GRIB files and SCADA data are **never committed**. See `.gitignore`.
- Credentials (API keys, `.ecmwfapirc`) are **never committed**.
- All model artefacts (`*.pkl`, `*.pt`, `*.onnx`) live in `data/models/` which is git-ignored.
- Parquet outputs are git-ignored. Use DVC or cloud storage for data versioning.

---

## Glossary

| Term | Full name | What it means in this project |
|------|-----------|-------------------------------|
| DEE | Decorrelated Ensemble Engine | The core ML forecasting module — produces wind power forecasts structurally independent from NWP baselines |
| NWP | Numerical Weather Prediction | Physics-based atmospheric simulation models that forecast wind, temperature, and pressure over a grid |
| ECMWF | European Centre for Medium-Range Weather Forecasts | The leading global NWP model and industry benchmark — the baseline this project decorrelates from |
| GFS | Global Forecast System | Free NWP model operated by NOAA (US National Oceanic and Atmospheric Administration) |
| ICON | Icosahedral Nonhydrostatic model | High-resolution NWP model operated by DWD (Deutscher Wetterdienst — German weather service) |
| AROME | Application of Research to Operations at Mesoscale | Short-range high-resolution NWP operated by Météo-France, covering D+0 to D+2 only |
| SCADA | Supervisory Control and Data Acquisition | Real-time telemetry from wind turbines — power output, rotor speed, pitch angle, wind speed at hub height |
| GRIB | GRIdded Binary | Standard binary format used by meteorological agencies to distribute NWP forecast data |
| P10 / P50 / P90 | 10th / 50th / 90th percentile | Forecast uncertainty bounds — P50 is the median forecast, P10/P90 are the low/high confidence limits |
| BLH | Boundary Layer Height | Height of the turbulent mixing layer above ground — a key predictor of wind ramp risk |
| SHAP | SHapley Additive exPlanations | A method from game theory used here to explain which features drove each forecast, enabling trader trust |
| ρ (rho) | Pearson correlation coefficient | Measures how correlated the DEE forecast is with ECMWF — target is ρ < 0.5 |

---

## Roadmap

- [ ] DEE v0.1 — ingestion + feature engineering complete
- [ ] DEE v0.2 — base models trained and evaluated on pilot site
- [ ] DEE v0.3 — decorrelation stacker with ρ constraint
- [ ] DEE v1.0 — conformal intervals + trust score output
- [ ] Bid optimizer v0.1 — stochastic programming setup
- [ ] Trust scorer v0.1 — SHAP pipeline + trader dashboard
- [ ] Intraday rebalancing agent v0.1 — streaming architecture

---

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR. All contributions require tests and pass CI.

---

## Licence

MIT © 2025 — see [LICENSE](LICENSE).

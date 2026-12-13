# Unsupervised Regime Decomposition

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![scikit-learn 1.10.0](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![hmmlearn 0.3.3](https://img.shields.io/badge/hmmlearn-0.3.3-386641?style=flat-square)

## Overview

Research pipeline for identifying market regimes in daily multi-asset data and
testing SPY exposure rules. It uses PCA/SVD, K-Means, Ward clustering, Gaussian
mixture models, and Gaussian hidden Markov models (HMMs).

## Use cases

Use the state probabilities to review how a regime model classified a
historical stress period. Then compare how much return, volatility, and
drawdown would have changed if SPY exposure had been reduced when the model
identified stress. Start with the [stress-window comparison](results/tables/step8_stress_period_performance.csv)
to see how the rules behaved in specific periods.

## Quick start

Requires Python 3.12 and uv, plus internet access for the initial Yahoo Finance download.
Run these commands from the repository root.

```bash
uv sync --locked
uv run --locked python scripts/01_svd_pca_analysis.py
```

The first stage downloads daily data for SPY, QQQ, IWM, TLT, GLD, and VIX.
It computes PCA on the five ETF return series. The default download window
starts in 2000, with the shared return history starting in late 2004 when
GLD data become available.

## Usage

Run the remaining stages in order after the first command finishes.

```bash
uv run --locked python scripts/02_eda_preprocessing.py
uv run --locked python scripts/03_pca_clustering.py
uv run --locked python scripts/04_gmm_regimes.py
uv run --locked python scripts/05_hmm_regimes.py
uv run --locked python scripts/06_walk_forward_hmm.py
uv run --locked python scripts/07_regime_backtest.py
uv run --locked python scripts/08_backtest_robustness.py
```

Raw and intermediate data are cached under `data/`. Figures and tables are
written to `results/`. The first stage reuses its local cache unless you
pass `--force-download`. A fresh download can differ from the committed
results because the default end date is the latest available.

## How it works

1. The exploratory stages use PCA on standardized daily ETF returns to derive
   market factors. K-Means and Ward clustering produce hard assignments,
   a Gaussian mixture estimates state probabilities, and the Gaussian HMM
   models state transitions over time.
2. The [walk-forward HMM](scripts/06_walk_forward_hmm.py) uses the first three
   principal components, 20-day SPY realized volatility, and the VIX close.
   It refits PCA, the feature scaler, and the HMM on an expanding history,
   then assigns daily state probabilities in the next 63-trading-day block
   using observations available through each date. It orders states by a
   stress score computed on the training window so their IDs have a
   consistent interpretation.
3. The [backtest](scripts/07_regime_backtest.py) compares buy-and-hold with
   two exposure rules. The hard rule uses the most likely state. The scaled
   rule averages state exposures weighted by their probabilities. The default
   simulation applies exposure the next trading day and charges 1 basis point
   per unit of turnover.

## Results

The first three principal components explain 57.7%, 22.5%, and 15.1% of the
standardized return variance. In the saved backtest from 2010-02-18 to
2026-05-01, the overlays lowered volatility and drawdown at the cost of
return and Sharpe.

| Strategy | Total return | Annualized volatility | Sharpe | Maximum drawdown |
| --- | ---: | ---: | ---: | ---: |
| Buy-and-hold | 775.0% | 17.15% | 0.87 | -33.72% |
| Hard regime filter | 258.5% | 10.27% | 0.82 | -17.35% |
| Probability scaled | 259.9% | 10.18% | 0.83 | -18.00% |

The [backtest summary](results/tables/step7_backtest_summary.csv) also reports
average SPY exposure and turnover. The [daily exposure chart](results/figures/step7/exposures.png)
shows when each overlay reduced exposure.

## Checks

```bash
uv run --locked ruff check
uv run --locked python -m pytest -q
```

## Project structure

| Path | Purpose |
| --- | --- |
| [`scripts/`](scripts/) | Numbered stages from market data collection through robustness checks |
| [`src/regime_decomposition/`](src/regime_decomposition/) | Data, decomposition, regime models, and backtest logic |
| [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/) | Saved research outputs |
| [`tests/`](tests/) | Feature and model checks |

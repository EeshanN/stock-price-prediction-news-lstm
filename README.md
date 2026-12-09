# Reliance Industries (`RELIANCE.NS`) Stock Price Prediction

This repository contains a modernized, runnable version of `notebooks/Stock Price Prediction.ipynb` (originally written in 2021), which explores **numerical time-series forecasting** and **news-headline-driven movement/price prediction** for **Reliance Industries Limited (`RELIANCE.NS`)**.

---

## Project Structure

```text
.
├── notebooks/
│   └── Stock Price Prediction.ipynb   # Main analysis, NLP, ML, and LSTM notebook
├── scripts/
│   └── download_data.py               # Re-downloads public raw datasets & NLTK stopwords
├── data/
│   ├── raw/                           # Public input datasets (ignored by git)
│   │   ├── RELIANCE.NS.csv
│   │   ├── jan_rel.csv
│   │   └── india-news-headlines.csv
│   └── processed/                     # Generated train/test/fold splits (ignored by git)
│       ├── train.csv
│       ├── test.csv
│       └── train_folds.csv
├── .gitignore
├── requirements.txt
└── README.md
```

---

## What the Code Does

The iPython notebook does the Stoch price Prediction and Textual Analysis across five stages:

### 1. Numerical Analysis & Monte Carlo Simulation (GBM)
- Loads historical `RELIANCE.NS` daily OHLCV prices (`2001-01-01` to `2020-12-31`, `data/raw/RELIANCE.NS.csv`) and January 2021 actuals (`data/raw/jan_rel.csv`).
- Forward-fills missing values and plots historical `Close` prices.
- Simulates 10 future price paths for January 2021 using **Geometric Brownian Motion (GBM)** driven by historical daily return volatility ($\sigma$) and compares them against actual January 2021 prices.
- Runs an **Augmented Dickey-Fuller (ADF)** test confirming the closing-price series is non-stationary (`p ≈ 0.995`).

### 2. Univariate Time-Series Forecasting (`Auto ARIMA`)
- Splits the historical `Close` series 80/20 into train (`3,991` days) and validation (`998` days).
- Fits `pmdarima.auto_arima` to automatically select `(p, d, q)` orders, forecasts over the validation horizon, plots actual vs. predicted prices, and reports validation RMSE.

### 3. Trend & Seasonality Forecasting (`Prophet`)
- Formats `Date` (`ds`) and `Close` (`y`) for `prophet.Prophet`.
- Generates a 31-day future forecast, plots trend and seasonality components, and evaluates historical forecast error via `cross_validation` (`initial='1200 days'`, `period='180 days'`, `horizon='365 days'`) and `plot_cross_validation_metric`.

### 4. Textual Analysis & Next-Day Direction ("Indicator") Classification
- Loads the **India News Headlines** dataset (`data/raw/india-news-headlines.csv`, ~3.88M Times of India headlines).
- Normalizes text (lowercasing, contraction expansion via `contractions`, regex punctuation removal), deduplicates headlines, and concatenates all headlines per `publish_date`.
- Inner-joins daily headlines with `RELIANCE.NS` prices on `Date` and constructs a binary target `indicator`:
  - `1` if `Close[t+1] > Close[t]`
  - `0` otherwise
- Splits the merged data 70/30 into `data/processed/train.csv` (`3,470` rows) and `data/processed/test.csv` (`1,488` rows), applies NLTK stopword removal + Porter stemming, and builds 5-fold Stratified Cross-Validation (`data/processed/train_folds.csv`).
- Evaluates `RandomForestClassifier`, `LogisticRegression`, and `GaussianNB` (with `TruncatedSVD` for sparse-to-dense conversion) across:
  - Unigram Bag-of-Words (`CountVectorizer(ngram_range=(1, 1))`)
  - Bigram Bag-of-Words (`CountVectorizer(ngram_range=(2, 2))`)
  - Bigram TF-IDF (`TfidfVectorizer(ngram_range=(2, 2))`)
- Tunes `LogisticRegression` and `RandomForestClassifier` hyperparameters using Bayesian optimization (`hyperopt` TPE).

### 5. Deep Learning Stock Price Forecasting (`LSTM`)
- Scales `Close` prices from `data/processed/train.csv` to `[0, 1]` using `MinMaxScaler`.
- Builds sliding 101-step input sequences consisting of `100` past scaled `Close` prices concatenated with the day's news-derived `indicator`, predicting the next day's `Close` price.
- Trains a 3-layer stacked **LSTM** (`50` units per layer + `Dense(1)`, `adam` optimizer, MSE loss) for 25 epochs and reports inverse-transformed train and test RMSE.

---

## Datasets

The original 2021 CSV files were reconstructed from their public sources:

| File | Source | Description |
| :--- | :--- | :--- |
| `data/raw/RELIANCE.NS.csv` | Yahoo Finance (`yfinance`, `2001-01-01` to `2020-12-31`) | 4,989 daily OHLCV rows for Reliance Industries (`RELIANCE.NS`) |
| `data/raw/jan_rel.csv` | Yahoo Finance (`yfinance`, `2021-01-01` to `2021-01-29`) | 20 daily OHLCV rows for January 2021 |
| `data/raw/india-news-headlines.csv` | Kaggle ([`therohk/india-headlines-news-dataset`](https://www.kaggle.com/datasets/therohk/india-headlines-news-dataset)) | 3,876,557 Times of India headlines (`publish_date`, `headline_category`, `headline_text`) |

---

## Environment Setup (`.venv`)

All dependencies are isolated inside the local Python 3.11 virtual environment (`.venv`) with a registered Jupyter kernel named `stock-price-venv`.

### Using the existing `.venv`
- **VS Code / JupyterLab:** Open `notebooks/Stock Price Prediction.ipynb` and select the **`Python (.venv)`** (`stock-price-venv`) kernel.
- **CLI execution:**
  ```bash
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=stock-price-venv \
    "notebooks/Stock Price Prediction.ipynb"
  ```

### Recreating from scratch
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name stock-price-venv --display-name "Python (.venv)"
python scripts/download_data.py
```

---

## Summary of Compatibility & Bug Fixes Applied

To make the original 2021 notebook execute cleanly top-to-bottom on Python 3.11 without changing its core logic:
1. **Updated deprecated imports/APIs:** Migrated `fbprophet` to `prophet`, replaced deprecated `df.fillna(method='ffill')` with `df.ffill()`, and removed the unused `LGBMClassifier` import.
2. **Fixed out-of-order `df` mutations:** Kept `df` indexed by `Date` intact while using dedicated copies (`df_prophet` for Prophet and `df_prices` for headline merging) so downstream cells no longer hit `KeyError: 'Date'`.
3. **Removed brittle positional indexing:** Replaced hardcoded `df.iloc[4996, 3]` and `x = np.arange(1, 32)` in the GBM simulation with `df['Close'].iloc[-1]` and dynamic `len(prediction)` lengths; referenced `'Close'` by name in the ARIMA split.
4. **Fixed `auto_arima` with irregular trading dates:** Passed `train.values` to `auto_arima` / `fit` to avoid `statsmodels` `ValueError: No supported index is available.` on trading-day `DatetimeIndex` gaps.
5. **Fixed cross-validation & NLP pipeline bugs:** Loaded `train.csv`/`test.csv` before calling `create_folds` (and assigned `train = create_folds(train)`), added `.fillna('')` guards, parameterized `run_folds` so Unigram BOW, Bigram BOW, and Bigram TF-IDF match their section headings, and added `TruncatedSVD` for `GaussianNB` so sparse matrices don't raise `TypeError`.
6. **Fixed Hyperopt search spaces:** Fixed the `'l1,'` typo and invalid `LogisticRegression` solver/penalty combinations using `l1_ratio` for `scikit-learn 1.9`, fixed `RandomForestClassifier` integer `max_depth` / `'sqrt'` `max_features` / non-zero `min_samples_*` bounds, and capped trial counts so tuning completes reliably.
7. **Location-independent data paths:** Added `ROOT_DIR`, `RAW_DIR`, and `PROCESSED_DIR` path resolution in cell 0 so the notebook resolves `data/raw/` and `data/processed/` whether launched from `notebooks/` or the project root.

"""Download public stock price and news headline datasets into data/raw/."""

from pathlib import Path
import shutil
import os

import kagglehub
import nltk
import yfinance as yf


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PRICE_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_stock_data() -> None:
    """Fetch RELIANCE.NS historical (2001-2020) and Jan 2021 stock data."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    hist = yf.download(
        "RELIANCE.NS",
        start="2001-01-01",
        end="2021-01-01",
        auto_adjust=False,
        multi_level_index=False,
    ).reset_index()[PRICE_COLUMNS]
    hist.to_csv(RAW_DIR / "RELIANCE.NS.csv", index=False)

    jan = yf.download(
        "RELIANCE.NS",
        start="2021-01-01",
        end="2021-02-01",
        auto_adjust=False,
        multi_level_index=False,
    ).reset_index()[PRICE_COLUMNS]
    jan.to_csv(RAW_DIR / "jan_rel.csv", index=False)


def download_news_data() -> None:
    """Fetch the India News Headlines dataset from Kaggle into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = Path(kagglehub.dataset_download("therohk/india-headlines-news-dataset"))
    for fname in os.listdir(cache_path):
        if fname.endswith(".csv"):
            shutil.copy(cache_path / fname, RAW_DIR / fname)


def download_nltk_stopwords() -> None:
    """Ensure NLTK English stopwords are available inside the virtual environment."""
    venv_nltk = ROOT_DIR / ".venv" / "nltk_data"
    download_dir = venv_nltk if (ROOT_DIR / ".venv").exists() else None
    nltk.download("stopwords", download_dir=str(download_dir) if download_dir else None, quiet=True)


if __name__ == "__main__":
    download_stock_data()
    download_news_data()
    download_nltk_stopwords()
    print(f"Datasets ready in {RAW_DIR}")

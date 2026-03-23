"""
data_loader.py — OHLCV Data Acquisition & Loading
===================================================
Downloads financial OHLCV data via yfinance and provides
fallback synthetic data generation for environments without
internet access.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def download_ohlcv(ticker: str = "GC=F", period: str = "2y",
                   interval: str = "1h", output_dir: str = "data/input") -> str:
    """
    Download OHLCV data using yfinance.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g., 'GC=F' for Gold Futures)
        period: Data period (e.g., '2y', '1y', '6mo')
        interval: Bar interval (e.g., '1h', '1d', '5m')
        output_dir: Directory to save the CSV file

    Returns:
        Path to the saved CSV file
    """
    try:
        import yfinance as yf
        print(f"[DATA] Downloading {ticker} | period={period} | interval={interval}")

        data = yf.download(ticker, period=period, interval=interval, progress=False)

        if data.empty:
            print(f"[WARN] No data returned for {ticker}. Generating synthetic data.")
            return generate_synthetic_data(output_dir)

        # Flatten multi-level columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Standardize column names
        data.columns = [c.lower() for c in data.columns]
        data.index.name = "timestamp"

        # Ensure required columns exist
        required = ["open", "high", "low", "close", "volume"]
        for col in required:
            if col not in data.columns:
                raise ValueError(f"Missing column: {col}")

        data = data[required]
        data = data.dropna()

        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, "xauusd_1h.csv")
        data.to_csv(filepath)

        print(f"[DATA] Saved {len(data)} rows → {filepath}")
        return filepath

    except ImportError:
        print("[WARN] yfinance not installed. Generating synthetic data.")
        return generate_synthetic_data(output_dir)
    except Exception as e:
        print(f"[WARN] Download failed: {e}. Generating synthetic data.")
        return generate_synthetic_data(output_dir)


def generate_synthetic_data(output_dir: str = "data/input",
                            n_rows: int = 5000,
                            base_price: float = 1950.0) -> str:
    """
    Generate synthetic OHLCV data resembling gold futures price action.
    Uses geometric Brownian motion for realistic price dynamics.

    Args:
        output_dir: Directory to save the CSV file
        n_rows: Number of data rows to generate
        base_price: Starting price level

    Returns:
        Path to the saved CSV file
    """
    print(f"[DATA] Generating {n_rows} rows of synthetic OHLCV data...")
    np.random.seed(42)

    # Geometric Brownian Motion parameters
    dt = 1.0 / (252 * 6.5)  # ~1 hour in trading years
    mu = 0.05               # annualized drift
    sigma = 0.15            # annualized volatility

    # Generate log returns
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.randn(n_rows)
    prices = base_price * np.exp(np.cumsum(log_returns))

    # Generate OHLCV from close prices
    spreads = np.abs(np.random.randn(n_rows)) * 2.0  # typical spread

    timestamps = pd.date_range(
        start=datetime.now() - timedelta(hours=n_rows),
        periods=n_rows,
        freq="1h"
    )

    df = pd.DataFrame({
        "open": prices + np.random.randn(n_rows) * 0.5,
        "high": prices + spreads,
        "low": prices - spreads,
        "close": prices,
        "volume": np.random.randint(100, 50000, size=n_rows).astype(float)
    }, index=timestamps)

    df.index.name = "timestamp"

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "xauusd_1h.csv")
    df.to_csv(filepath)

    print(f"[DATA] Saved {len(df)} rows of synthetic data → {filepath}")
    return filepath


def load_ohlcv(filepath: str) -> pd.DataFrame:
    """
    Load OHLCV data from CSV.

    Args:
        filepath: Path to the CSV file

    Returns:
        pandas DataFrame with columns: open, high, low, close, volume
    """
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    print(f"[DATA] Loaded {len(df)} rows from {filepath}")
    return df


if __name__ == "__main__":
    # Quick test
    path = download_ohlcv()
    df = load_ohlcv(path)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Date range: {df.index[0]} → {df.index[-1]}")

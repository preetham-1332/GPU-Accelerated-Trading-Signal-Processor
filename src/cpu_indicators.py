"""
cpu_indicators.py — CPU-Based Financial Indicator Implementations
==================================================================
Pure NumPy implementations of the same 6 indicators as kernels.py.
Used as the CPU baseline for benchmarking against GPU kernels.
"""

import numpy as np


def cpu_sma(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """Simple Moving Average using NumPy rolling sum."""
    output = np.zeros(len(prices))
    cumsum = np.cumsum(prices)
    output[window - 1:] = (cumsum[window - 1:] - np.concatenate(
        ([0], cumsum[:-window]))) / window
    return output


def cpu_ema(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """Exponential Moving Average — sequential loop."""
    alpha = 2.0 / (window + 1)
    output = np.zeros(len(prices))
    output[0] = prices[0]
    for i in range(1, len(prices)):
        output[i] = alpha * prices[i] + (1 - alpha) * output[i - 1]
    return output


def cpu_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index — sequential computation."""
    n = len(prices)
    rsi = np.full(n, 50.0)

    diffs = np.diff(prices, prepend=prices[0])
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)

    if n <= period:
        return rsi

    avg_gain = np.mean(gains[1:period + 1])
    avg_loss = np.mean(losses[1:period + 1])

    for i in range(period, n):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


def cpu_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
            period: int = 14) -> np.ndarray:
    """Average True Range — true range then SMA."""
    n = len(close)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]

    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)

    return cpu_sma(tr, period)


def cpu_bollinger_bands(prices: np.ndarray, window: int = 20,
                        num_std: float = 2.0):
    """Bollinger Bands — SMA ± num_std * rolling stddev."""
    n = len(prices)
    middle = cpu_sma(prices, window)
    std_dev = np.zeros(n)

    for i in range(window - 1, n):
        segment = prices[i - window + 1:i + 1]
        std_dev[i] = np.std(segment)

    upper = middle + num_std * std_dev
    lower = middle - num_std * std_dev
    return upper, middle, lower


def cpu_zscore(prices: np.ndarray) -> np.ndarray:
    """Z-Score normalization."""
    mean = np.mean(prices)
    std = np.std(prices)
    if std == 0:
        return np.zeros(len(prices))
    return (prices - mean) / std


def compute_all_indicators_cpu(close, high, low, ema_window=20, sma_window=20,
                               rsi_period=14, atr_period=14, bb_window=20):
    """Compute all 6 indicators on CPU. Returns dict of numpy arrays."""
    sma = cpu_sma(close, sma_window)
    ema = cpu_ema(close, ema_window)
    rsi = cpu_rsi(close, rsi_period)
    atr = cpu_atr(high, low, close, atr_period)
    upper, middle, lower = cpu_bollinger_bands(close, bb_window)
    zscore = cpu_zscore(close)

    return {
        "sma": sma, "ema": ema, "rsi": rsi, "atr": atr,
        "bb_upper": upper, "bb_middle": middle, "bb_lower": lower,
        "zscore": zscore,
    }

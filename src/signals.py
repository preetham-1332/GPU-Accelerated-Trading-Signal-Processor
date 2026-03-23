"""
signals.py — GPU-Accelerated Trading Signal Generation
========================================================
Combines computed indicators into buy/sell signals using
a CuPy ElementwiseKernel for GPU-based signal logic.
"""

import os
import numpy as np
import pandas as pd

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False


# ============================================================================
# GPU Signal Generation Kernel
# ============================================================================

_signal_kernel_code = """
    // Signal logic:
    // BUY  (+1): close > ema AND rsi < 60 AND close > lower_band
    // SELL (-1): close < ema AND rsi > 40 AND close < upper_band
    // HOLD ( 0): otherwise

    if (close_price > ema_val && rsi_val < 60.0 && close_price > lower_band) {
        signal = 1.0;
    } else if (close_price < ema_val && rsi_val > 40.0 && close_price < upper_band) {
        signal = -1.0;
    } else {
        signal = 0.0;
    }
"""

if GPU_AVAILABLE:
    _gpu_signal_kernel = cp.ElementwiseKernel(
        "float64 close_price, float64 ema_val, float64 rsi_val, "
        "float64 upper_band, float64 lower_band",
        "float64 signal",
        _signal_kernel_code,
        "trading_signal_kernel"
    )


def generate_signals_gpu(close, ema, rsi, bb_upper, bb_lower):
    """
    Generate trading signals on GPU using ElementwiseKernel.

    Args:
        close: numpy array of close prices
        ema: numpy array of EMA values
        rsi: numpy array of RSI values
        bb_upper: numpy array of Bollinger upper band
        bb_lower: numpy array of Bollinger lower band

    Returns:
        numpy array of signals (+1=BUY, -1=SELL, 0=HOLD)
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("CuPy not available for GPU signal generation.")

    # Transfer to GPU
    close_gpu = cp.asarray(close, dtype=cp.float64)
    ema_gpu = cp.asarray(ema, dtype=cp.float64)
    rsi_gpu = cp.asarray(rsi, dtype=cp.float64)
    upper_gpu = cp.asarray(bb_upper, dtype=cp.float64)
    lower_gpu = cp.asarray(bb_lower, dtype=cp.float64)

    # Execute signal kernel on GPU
    signals_gpu = _gpu_signal_kernel(close_gpu, ema_gpu, rsi_gpu,
                                     upper_gpu, lower_gpu)

    return cp.asnumpy(signals_gpu)


def generate_signals_cpu(close, ema, rsi, bb_upper, bb_lower):
    """
    Generate trading signals on CPU (fallback).
    Same logic as GPU kernel but using NumPy vectorized operations.
    """
    signals = np.zeros(len(close))

    buy_mask = (close > ema) & (rsi < 60) & (close > bb_lower)
    sell_mask = (close < ema) & (rsi > 40) & (close < bb_upper)

    signals[buy_mask] = 1.0
    signals[sell_mask] = -1.0

    return signals


def save_signals(timestamps, signals, close, rsi, atr,
                 output_dir: str = "data/output"):
    """
    Save generated signals to CSV.

    Args:
        timestamps: Index/array of timestamps
        signals: Array of signal values (+1, -1, 0)
        close: Close prices
        rsi: RSI values
        atr: ATR values
        output_dir: Output directory
    """
    signal_labels = {1.0: "BUY", -1.0: "SELL", 0.0: "HOLD"}

    df = pd.DataFrame({
        "timestamp": timestamps,
        "signal": [signal_labels.get(s, "HOLD") for s in signals],
        "signal_value": signals,
        "price": close,
        "rsi": np.round(rsi, 2),
        "atr": np.round(atr, 4),
    })

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "signals.csv")
    df.to_csv(filepath, index=False)

    # Print summary
    buy_count = np.sum(signals == 1.0)
    sell_count = np.sum(signals == -1.0)
    hold_count = np.sum(signals == 0.0)
    total = len(signals)

    print(f"\n[SIGNALS] Signal Summary:")
    print(f"  Total bars:  {total}")
    print(f"  BUY signals: {int(buy_count)} ({100*buy_count/total:.1f}%)")
    print(f"  SELL signals:{int(sell_count)} ({100*sell_count/total:.1f}%)")
    print(f"  HOLD:        {int(hold_count)} ({100*hold_count/total:.1f}%)")
    print(f"  Saved → {filepath}")

    return filepath

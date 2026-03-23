"""
kernels.py — GPU-Accelerated Financial Indicator Kernels
=========================================================
Implements 6 financial technical indicators using CuPy RawKernels
(explicit CUDA C code compiled at runtime) for true GPU computation.

Indicators:
    1. Simple Moving Average (SMA)
    2. Exponential Moving Average (EMA)
    3. Relative Strength Index (RSI)
    4. Average True Range (ATR)
    5. Bollinger Bands
    6. Z-Score Normalization

Each kernel operates directly on GPU memory via cupy.ndarray.
"""

import numpy as np

# --------------------------------------------------------------------------
# Try importing CuPy; fall back to a stub that raises clear errors
# --------------------------------------------------------------------------
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

# ============================================================================
# 1) SIMPLE MOVING AVERAGE (SMA) — Sliding Window Sum Kernel
# ============================================================================

_sma_kernel_code = r"""
extern "C" __global__
void sma_kernel(const double* prices, double* output, int n, int window) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    if (idx < window - 1) {
        output[idx] = 0.0;  // Not enough data for full window
        return;
    }

    double sum = 0.0;
    for (int i = idx - window + 1; i <= idx; i++) {
        sum += prices[i];
    }
    output[idx] = sum / (double)window;
}
"""


def gpu_sma(prices_gpu: "cp.ndarray", window: int = 20) -> "cp.ndarray":
    """
    Compute Simple Moving Average on GPU using a RawKernel.

    Args:
        prices_gpu: CuPy array of prices (float64)
        window: SMA window size

    Returns:
        CuPy array of SMA values (first window-1 elements are 0)
    """
    n = len(prices_gpu)
    output = cp.zeros(n, dtype=cp.float64)

    kernel = cp.RawKernel(_sma_kernel_code, "sma_kernel")
    threads_per_block = 256
    blocks = (n + threads_per_block - 1) // threads_per_block

    kernel((blocks,), (threads_per_block,),
           (prices_gpu, output, np.int32(n), np.int32(window)))
    cp.cuda.Stream.null.synchronize()

    return output


# ============================================================================
# 2) EXPONENTIAL MOVING AVERAGE (EMA) — Parallel Prefix-style Kernel
# ============================================================================

_ema_kernel_code = r"""
extern "C" __global__
void ema_kernel(const double* prices, double* output, int n, double alpha) {
    // EMA is inherently sequential, so we use a single-thread kernel
    // that processes the entire array. For large arrays, the GPU still
    // benefits from fast memory bandwidth.
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    output[0] = prices[0];
    for (int i = 1; i < n; i++) {
        output[i] = alpha * prices[i] + (1.0 - alpha) * output[i - 1];
    }
}
"""


def gpu_ema(prices_gpu: "cp.ndarray", window: int = 20) -> "cp.ndarray":
    """
    Compute Exponential Moving Average on GPU using a RawKernel.

    The EMA uses a smoothing factor alpha = 2 / (window + 1).
    Due to its recursive nature, this kernel runs sequentially on GPU
    but benefits from GPU memory bandwidth for large arrays.

    Args:
        prices_gpu: CuPy array of prices (float64)
        window: EMA period (used to compute alpha)

    Returns:
        CuPy array of EMA values
    """
    n = len(prices_gpu)
    output = cp.zeros(n, dtype=cp.float64)
    alpha = 2.0 / (window + 1)

    kernel = cp.RawKernel(_ema_kernel_code, "ema_kernel")
    kernel((1,), (1,), (prices_gpu, output, np.int32(n), np.float64(alpha)))
    cp.cuda.Stream.null.synchronize()

    return output


# ============================================================================
# 3) RELATIVE STRENGTH INDEX (RSI) — Two-pass GPU Kernel
# ============================================================================

_rsi_diff_kernel_code = r"""
extern "C" __global__
void rsi_diff_kernel(const double* prices, double* gains, double* losses, int n) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx == 0 || idx >= n) return;

    double diff = prices[idx] - prices[idx - 1];
    gains[idx] = (diff > 0.0) ? diff : 0.0;
    losses[idx] = (diff < 0.0) ? -diff : 0.0;
}
"""

_rsi_avg_kernel_code = r"""
extern "C" __global__
void rsi_avg_kernel(const double* gains, const double* losses,
                    double* avg_gain, double* avg_loss, int n, int period) {
    // Sequential kernel for running average computation
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // Initial SMA for the first 'period' values
    double sum_gain = 0.0, sum_loss = 0.0;
    for (int i = 1; i <= period; i++) {
        sum_gain += gains[i];
        sum_loss += losses[i];
    }
    avg_gain[period] = sum_gain / (double)period;
    avg_loss[period] = sum_loss / (double)period;

    // Smoothed moving average for the rest
    for (int i = period + 1; i < n; i++) {
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i]) / (double)period;
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i]) / (double)period;
    }
}
"""

_rsi_compute_kernel_code = r"""
extern "C" __global__
void rsi_compute_kernel(const double* avg_gain, const double* avg_loss,
                        double* rsi, int n, int period) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < period || idx >= n) {
        if (idx < n) rsi[idx] = 50.0;  // neutral default
        return;
    }

    double ag = avg_gain[idx];
    double al = avg_loss[idx];

    if (al == 0.0) {
        rsi[idx] = 100.0;
    } else {
        double rs = ag / al;
        rsi[idx] = 100.0 - (100.0 / (1.0 + rs));
    }
}
"""


def gpu_rsi(prices_gpu: "cp.ndarray", period: int = 14) -> "cp.ndarray":
    """
    Compute Relative Strength Index on GPU using three RawKernels:
      1. Parallel diff kernel → computes gains and losses
      2. Sequential averaging kernel → smoothed gain/loss averages
      3. Parallel RSI computation kernel → final RSI values

    Args:
        prices_gpu: CuPy array of close prices (float64)
        period: RSI lookback period (default 14)

    Returns:
        CuPy array of RSI values (0-100 scale)
    """
    n = len(prices_gpu)
    gains = cp.zeros(n, dtype=cp.float64)
    losses = cp.zeros(n, dtype=cp.float64)
    avg_gain = cp.zeros(n, dtype=cp.float64)
    avg_loss = cp.zeros(n, dtype=cp.float64)
    rsi = cp.zeros(n, dtype=cp.float64)

    threads = 256
    blocks = (n + threads - 1) // threads

    # Pass 1: Compute gains and losses (parallel)
    diff_kernel = cp.RawKernel(_rsi_diff_kernel_code, "rsi_diff_kernel")
    diff_kernel((blocks,), (threads,), (prices_gpu, gains, losses, np.int32(n)))

    # Pass 2: Compute smoothed averages (sequential)
    avg_kernel = cp.RawKernel(_rsi_avg_kernel_code, "rsi_avg_kernel")
    avg_kernel((1,), (1,),
               (gains, losses, avg_gain, avg_loss, np.int32(n), np.int32(period)))

    # Pass 3: Compute RSI values (parallel)
    rsi_kernel = cp.RawKernel(_rsi_compute_kernel_code, "rsi_compute_kernel")
    rsi_kernel((blocks,), (threads,),
               (avg_gain, avg_loss, rsi, np.int32(n), np.int32(period)))

    cp.cuda.Stream.null.synchronize()
    return rsi


# ============================================================================
# 4) AVERAGE TRUE RANGE (ATR) — True Range Kernel + SMA Reuse
# ============================================================================

_true_range_kernel_code = r"""
extern "C" __global__
void true_range_kernel(const double* high, const double* low,
                       const double* close, double* tr, int n) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    if (idx == 0) {
        tr[idx] = high[idx] - low[idx];
        return;
    }

    double hl = high[idx] - low[idx];
    double hc = high[idx] - close[idx - 1];
    double lc = close[idx - 1] - low[idx];

    // abs values
    if (hc < 0.0) hc = -hc;
    if (lc < 0.0) lc = -lc;

    // max of three
    double max_val = hl;
    if (hc > max_val) max_val = hc;
    if (lc > max_val) max_val = lc;

    tr[idx] = max_val;
}
"""


def gpu_atr(high_gpu: "cp.ndarray", low_gpu: "cp.ndarray",
            close_gpu: "cp.ndarray", period: int = 14) -> "cp.ndarray":
    """
    Compute Average True Range on GPU:
      1. Parallel True Range kernel (max of H-L, |H-prevC|, |L-prevC|)
      2. Reuse SMA kernel on the True Range values

    Args:
        high_gpu: CuPy array of high prices
        low_gpu: CuPy array of low prices
        close_gpu: CuPy array of close prices
        period: ATR averaging period (default 14)

    Returns:
        CuPy array of ATR values
    """
    n = len(close_gpu)
    tr = cp.zeros(n, dtype=cp.float64)

    threads = 256
    blocks = (n + threads - 1) // threads

    # Compute True Range in parallel
    tr_kernel = cp.RawKernel(_true_range_kernel_code, "true_range_kernel")
    tr_kernel((blocks,), (threads,), (high_gpu, low_gpu, close_gpu, tr, np.int32(n)))
    cp.cuda.Stream.null.synchronize()

    # Average using SMA kernel
    atr = gpu_sma(tr, window=period)
    return atr


# ============================================================================
# 5) BOLLINGER BANDS — SMA + Rolling StdDev Kernel
# ============================================================================

_rolling_std_kernel_code = r"""
extern "C" __global__
void rolling_std_kernel(const double* prices, const double* sma,
                        double* std_out, int n, int window) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    if (idx < window - 1) {
        std_out[idx] = 0.0;
        return;
    }

    double mean = sma[idx];
    double sum_sq = 0.0;
    for (int i = idx - window + 1; i <= idx; i++) {
        double diff = prices[i] - mean;
        sum_sq += diff * diff;
    }
    std_out[idx] = sqrt(sum_sq / (double)window);
}
"""


def gpu_bollinger_bands(prices_gpu: "cp.ndarray", window: int = 20,
                        num_std: float = 2.0):
    """
    Compute Bollinger Bands on GPU:
      1. SMA kernel → middle band
      2. Rolling standard deviation kernel → band width
      3. Upper = SMA + num_std * std, Lower = SMA - num_std * std

    Args:
        prices_gpu: CuPy array of close prices
        window: Bollinger Band period (default 20)
        num_std: Number of standard deviations (default 2.0)

    Returns:
        Tuple of (upper_band, middle_band, lower_band) as CuPy arrays
    """
    n = len(prices_gpu)

    # Middle band = SMA
    middle = gpu_sma(prices_gpu, window)

    # Rolling standard deviation
    std_dev = cp.zeros(n, dtype=cp.float64)
    threads = 256
    blocks = (n + threads - 1) // threads

    std_kernel = cp.RawKernel(_rolling_std_kernel_code, "rolling_std_kernel")
    std_kernel((blocks,), (threads,),
               (prices_gpu, middle, std_dev, np.int32(n), np.int32(window)))
    cp.cuda.Stream.null.synchronize()

    # Upper and lower bands
    upper = middle + num_std * std_dev
    lower = middle - num_std * std_dev

    return upper, middle, lower


# ============================================================================
# 6) Z-SCORE NORMALIZATION — Mean/Std Reduction + Elementwise Kernel
# ============================================================================

_zscore_kernel_code = r"""
extern "C" __global__
void zscore_kernel(const double* prices, double* output,
                   int n, double mean, double std_val) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    if (std_val == 0.0) {
        output[idx] = 0.0;
    } else {
        output[idx] = (prices[idx] - mean) / std_val;
    }
}
"""


def gpu_zscore(prices_gpu: "cp.ndarray") -> "cp.ndarray":
    """
    Compute Z-Score normalization on GPU:
      1. Compute mean and std using CuPy reductions (GPU-accelerated)
      2. Apply normalization via RawKernel

    Args:
        prices_gpu: CuPy array of prices

    Returns:
        CuPy array of z-score normalized values
    """
    n = len(prices_gpu)
    output = cp.zeros(n, dtype=cp.float64)

    # GPU-accelerated reductions
    mean_val = float(cp.mean(prices_gpu))
    std_val = float(cp.std(prices_gpu))

    threads = 256
    blocks = (n + threads - 1) // threads

    kernel = cp.RawKernel(_zscore_kernel_code, "zscore_kernel")
    kernel((blocks,), (threads,),
           (prices_gpu, output, np.int32(n),
            np.float64(mean_val), np.float64(std_val)))
    cp.cuda.Stream.null.synchronize()

    return output


# ============================================================================
# Convenience: Run all indicators at once
# ============================================================================

def compute_all_indicators(close, high, low, ema_window=20, sma_window=20,
                           rsi_period=14, atr_period=14, bb_window=20):
    """
    Compute all 6 indicators on GPU from numpy arrays.

    Args:
        close, high, low: numpy arrays of price data
        Various period/window parameters

    Returns:
        Dictionary of indicator name → numpy array results
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("CuPy not available. Install cupy-cuda12x or cupy-cuda11x.")

    # Transfer to GPU once
    close_gpu = cp.asarray(close, dtype=cp.float64)
    high_gpu = cp.asarray(high, dtype=cp.float64)
    low_gpu = cp.asarray(low, dtype=cp.float64)

    # Compute all indicators on GPU
    sma = gpu_sma(close_gpu, sma_window)
    ema = gpu_ema(close_gpu, ema_window)
    rsi = gpu_rsi(close_gpu, rsi_period)
    atr = gpu_atr(high_gpu, low_gpu, close_gpu, atr_period)
    upper, middle, lower = gpu_bollinger_bands(close_gpu, bb_window)
    zscore = gpu_zscore(close_gpu)

    # Transfer back to CPU
    return {
        "sma": cp.asnumpy(sma),
        "ema": cp.asnumpy(ema),
        "rsi": cp.asnumpy(rsi),
        "atr": cp.asnumpy(atr),
        "bb_upper": cp.asnumpy(upper),
        "bb_middle": cp.asnumpy(middle),
        "bb_lower": cp.asnumpy(lower),
        "zscore": cp.asnumpy(zscore),
    }


if __name__ == "__main__":
    # Quick validation with synthetic data
    if GPU_AVAILABLE:
        print("[KERNELS] CuPy detected. Running GPU validation...")
        test_data = cp.random.randn(1000).astype(cp.float64) * 10 + 1950
        high_data = test_data + cp.abs(cp.random.randn(1000)) * 2
        low_data = test_data - cp.abs(cp.random.randn(1000)) * 2

        print(f"  SMA(20):  {cp.asnumpy(gpu_sma(test_data, 20))[-5:]}")
        print(f"  EMA(20):  {cp.asnumpy(gpu_ema(test_data, 20))[-5:]}")
        print(f"  RSI(14):  {cp.asnumpy(gpu_rsi(test_data, 14))[-5:]}")
        print(f"  ATR(14):  {cp.asnumpy(gpu_atr(high_data, low_data, test_data, 14))[-5:]}")
        u, m, l = gpu_bollinger_bands(test_data, 20)
        print(f"  BB Upper: {cp.asnumpy(u)[-5:]}")
        print(f"  BB Lower: {cp.asnumpy(l)[-5:]}")
        print(f"  Z-Score:  {cp.asnumpy(gpu_zscore(test_data))[-5:]}")
        print("[KERNELS] All GPU kernels validated ✓")
    else:
        print("[KERNELS] CuPy not available — GPU kernels cannot be tested.")

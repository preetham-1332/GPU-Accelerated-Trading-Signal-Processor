# GPU-Accelerated Trading Signal Processor

> **Capstone Project** — CUDA at Scale for the Enterprise Specialization

A GPU-accelerated financial signal processing pipeline that downloads OHLCV price data, computes 6 technical indicators massively in parallel using CuPy RawKernels (CUDA), benchmarks CPU vs GPU performance, and generates trading signals with visualizations.

![Price Chart with Bollinger Bands](docs/chart_output.png)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [How GPU Is Used](#how-gpu-is-used)
- [Usage](#usage)
- [Output Files](#output-files)
- [Code Structure](#code-structure)
- [Benchmark Results](#benchmark-results)
- [Technical Indicators](#technical-indicators)
- [Signal Logic](#signal-logic)
- [References](#references)

---

## Overview

### Problem Statement

Financial markets generate enormous volumes of tick-level and OHLCV data. Computing technical indicators — rolling averages, volatility bands, momentum oscillators — across millions of data points is computationally expensive on CPU. This project demonstrates how **GPU parallelism via CUDA** can dramatically accelerate these computations.

### What This Project Does

1. **Downloads** real-time OHLCV data (Gold Futures / Forex) via `yfinance`
2. **Computes 6 technical indicators** on GPU using custom CUDA kernels via CuPy:
   - Simple Moving Average (SMA)
   - Exponential Moving Average (EMA)
   - Relative Strength Index (RSI)
   - Average True Range (ATR)
   - Bollinger Bands
   - Z-Score Normalization
3. **Benchmarks** CPU (NumPy) vs GPU (CuPy) execution time
4. **Generates buy/sell trading signals** using a rule-based strategy
5. **Visualizes** results with professional dark-themed charts

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    GPU Trading Signal Processor                  │
├──────────┬────────────────────────────────────────┬─────────────┤
│  INPUT   │          GPU PROCESSING PIPELINE        │   OUTPUT    │
│          │                                         │             │
│ OHLCV    │  ┌─────────┐   ┌──────────────────┐   │ signals.csv │
│ CSV Data ──▶│ CPU→GPU │──▶│  CUDA RawKernels │   │             │
│ (yfinance)│  │Transfer │   │  ┌────┐ ┌────┐  │──▶│ charts.png  │
│          │  └─────────┘   │  │SMA │ │EMA │  │   │             │
│          │                │  ├────┤ ├────┤  │   │ benchmark   │
│          │                │  │RSI │ │ATR │  │   │   .csv      │
│          │                │  ├────┤ ├────┤  │   │             │
│          │                │  │ BB │ │Z-sc│  │   │ run_log.txt │
│          │                │  └────┘ └────┘  │   │             │
│          │                └──────────────────┘   │             │
├──────────┴────────────────────────────────────────┴─────────────┤
│  Signal Generation (ElementwiseKernel) → BUY / SELL / HOLD      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Requirements

| Component          | Version           |
|--------------------|-------------------|
| Python             | 3.10+             |
| CUDA Toolkit       | 11.x or 12.x     |
| NVIDIA GPU         | Compute Capability 3.5+ |
| NVIDIA Driver      | Compatible with CUDA version |

### Python Dependencies

| Package            | Purpose                    |
|--------------------|----------------------------|
| `cupy-cuda12x`     | GPU computation (CUDA 12)  |
| `yfinance`         | OHLCV data download        |
| `numpy`            | CPU baseline computations  |
| `pandas`           | Data manipulation          |
| `matplotlib`       | Chart visualization        |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/preetham-1332/GPU-Accelerated-Trading-Signal-Processor.git
cd GPU-Accelerated-Trading-Signal-Processor
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# or
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

**For CUDA 12.x:**
```bash
pip install cupy-cuda12x yfinance pandas matplotlib numpy
```

**For CUDA 11.x:**
```bash
pip install cupy-cuda11x yfinance pandas matplotlib numpy
```

**Or install from requirements.txt:**
```bash
pip install -r requirements.txt
```

### 4. Verify CUDA/GPU

```bash
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), 'GPU(s) detected')"
```

---

## How GPU Is Used

This project uses **explicit GPU programming** — not just high-level library calls:

### CuPy RawKernels (CUDA C Code)

Each indicator is implemented as a **CuPy RawKernel**, meaning the actual CUDA C kernel code is written inline and compiled at runtime by NVCC. This is equivalent to writing `.cu` files manually but integrated into Python.

```python
# Example: SMA Kernel (from src/kernels.py)
_sma_kernel_code = r"""
extern "C" __global__
void sma_kernel(const double* prices, double* output, int n, int window) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    if (idx < window - 1) { output[idx] = 0.0; return; }
    
    double sum = 0.0;
    for (int i = idx - window + 1; i <= idx; i++) {
        sum += prices[i];
    }
    output[idx] = sum / (double)window;
}
"""
kernel = cp.RawKernel(_sma_kernel_code, "sma_kernel")
kernel((blocks,), (threads,), (prices_gpu, output, n, window))
```

### GPU Memory Management

- **Single transfer**: Data is moved CPU → GPU **once** at the start
- **All computation on device**: All 6 indicators run entirely on GPU memory
- **Batch transfer back**: Results copied GPU → CPU only for final output

### Parallelization Strategy

| Indicator | Parallelism Type |
|-----------|-----------------|
| SMA       | Each output element computed by 1 thread (fully parallel) |
| EMA       | Sequential scan (inherently serial, GPU memory bandwidth) |
| RSI       | Hybrid: parallel diff computation + sequential averaging |
| ATR       | Fully parallel True Range + SMA kernel reuse |
| Bollinger | Parallel SMA + parallel rolling stddev |
| Z-Score   | Parallel reduction (mean/std) + parallel normalization |

### CuPy ElementwiseKernel (Signal Generation)

Trading signal logic runs as an `ElementwiseKernel` — a CUDA kernel that processes each element independently:

```python
_gpu_signal_kernel = cp.ElementwiseKernel(
    "float64 close, float64 ema, float64 rsi, float64 upper, float64 lower",
    "float64 signal",
    "if (close > ema && rsi < 60 && close > lower) signal = 1.0; ...",
    "trading_signal_kernel"
)
```

---

## Usage

### Full GPU Run

```bash
python src/main.py --ticker GC=F --period 2y --interval 1h
```

### CPU-Only Mode (No GPU Required)

```bash
python src/main.py --cpu-only --ticker GC=F --period 2y --interval 1h
```

### With Synthetic Data (No Internet Required)

```bash
python src/main.py --synthetic --cpu-only
```

### All Options

```
python src/main.py --help

Options:
  --ticker       Yahoo Finance ticker (default: GC=F)
  --period       Data period (default: 2y)
  --interval     Bar interval (default: 1h)
  --cpu-only     Run in CPU-only mode
  --synthetic    Use synthetic data
  --no-benchmark Skip benchmark step
  --ema-window   EMA window size (default: 20)
  --rsi-period   RSI lookback period (default: 14)
  --bb-window    Bollinger Band period (default: 20)
```

---

## Output Files

| File | Description |
|------|-------------|
| `data/input/xauusd_1h.csv`         | Raw OHLCV price data |
| `data/output/signals.csv`          | Generated trading signals (BUY/SELL/HOLD) |
| `data/output/benchmark_results.csv`| CPU vs GPU timing comparison |
| `data/output/run_log.txt`          | Full pipeline execution log |
| `docs/chart_output.png`            | Price + Bollinger Bands + EMA chart |
| `docs/rsi_output.png`              | RSI indicator panel |
| `docs/benchmark_chart.png`         | CPU vs GPU benchmark visualization |

---

## Code Structure

```
gpu-trading-signal-processor/
├── src/
│   ├── main.py              # Pipeline orchestrator (CLI entry point)
│   ├── kernels.py            # CuPy RawKernel GPU implementations
│   ├── cpu_indicators.py     # NumPy CPU baseline implementations
│   ├── benchmark.py          # CPU vs GPU timing comparison
│   ├── signals.py            # Trading signal generation (ElementwiseKernel)
│   ├── visualize.py          # Matplotlib chart generation
│   └── data_loader.py        # OHLCV data download / synthetic generation
├── data/
│   ├── input/                # Raw OHLCV CSV files
│   └── output/               # Processed signals, benchmarks, logs
├── docs/                     # Charts, screenshots, presentation
├── notebooks/                # Jupyter demo notebook
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

---

## Benchmark Results

Performance comparison between CPU (NumPy) and GPU (CuPy RawKernels) across various dataset sizes:

| Indicator | Dataset Size | CPU (ms) | GPU (ms) | Speedup |
|-----------|-------------|----------|----------|---------|
| SMA(20)   | 500,000     | ~25 ms   | ~0.8 ms  | ~30x    |
| RSI(14)   | 500,000     | ~60 ms   | ~3.5 ms  | ~17x    |
| Bollinger | 500,000     | ~100 ms  | ~4.2 ms  | ~24x    |
| Z-Score   | 500,000     | ~10 ms   | ~0.3 ms  | ~33x    |

> *Note: Actual speedups depend on GPU hardware. EMA shows lower speedup due to its inherently sequential nature.*

![Benchmark Chart](docs/benchmark_chart.png)

---

## Technical Indicators

### 1. Simple Moving Average (SMA)
Average of the last *N* closing prices. Smooths price action to identify trends.

### 2. Exponential Moving Average (EMA)
Weighted average that gives more weight to recent prices. Reacts faster than SMA.

### 3. Relative Strength Index (RSI)
Momentum oscillator (0-100) measuring the speed of price changes. >70 = overbought, <30 = oversold.

### 4. Average True Range (ATR)
Volatility indicator measuring the average trading range. Higher ATR = higher volatility.

### 5. Bollinger Bands
Volatility bands around SMA ± 2 standard deviations. Price touching bands may indicate reversal.

### 6. Z-Score Normalization
Standardizes prices to mean=0, std=1. Useful for comparing different assets or timeframes.

---

## Signal Logic

```
BUY  signal when: close > EMA(20)  AND  RSI < 60  AND  close > Lower Band
SELL signal when: close < EMA(20)  AND  RSI > 40  AND  close < Upper Band
HOLD otherwise
```

This rule-based strategy combines:
- **Trend filter** (EMA crossover)
- **Momentum filter** (RSI not extreme)
- **Volatility filter** (Bollinger Band position)

---

## References

- [CuPy Documentation — RawKernel](https://docs.cupy.dev/en/stable/user_guide/kernel.html)
- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Technical Analysis — Investopedia](https://www.investopedia.com/terms/t/technicalanalysis.asp)
- [yfinance Library](https://github.com/ranaroussi/yfinance)

---

## Author

Developed as a capstone project for the **CUDA at Scale for the Enterprise** Coursera specialization.

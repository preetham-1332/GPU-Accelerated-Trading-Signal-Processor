"""
main.py — GPU-Accelerated Trading Signal Processor
=====================================================
Main pipeline orchestrator. Downloads OHLCV data, computes
technical indicators on GPU, generates trading signals,
runs benchmarks, and produces visualization charts.

Usage:
    python src/main.py --ticker GC=F --period 2y --interval 1h
    python src/main.py --cpu-only  # Run without GPU (CPU fallback)
"""

import os
import sys
import argparse
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import download_ohlcv, load_ohlcv, generate_synthetic_data
from cpu_indicators import compute_all_indicators_cpu
from signals import generate_signals_cpu, save_signals
from visualize import plot_price_with_indicators, plot_rsi, plot_benchmark

# Try importing GPU modules
try:
    import cupy as cp
    from kernels import compute_all_indicators, GPU_AVAILABLE
    from signals import generate_signals_gpu
    from benchmark import run_benchmark
except ImportError:
    GPU_AVAILABLE = False


def setup_logging(output_dir: str = "data/output"):
    """Configure logging to both console and file."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run_log.txt")

    # Create logger
    logger = logging.getLogger("gpu_trader")
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)

    # Formatter
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                           datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger, log_path


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="GPU-Accelerated Trading Signal Processor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py --ticker GC=F --period 2y --interval 1h
  python src/main.py --ticker EURUSD=X --period 1y --interval 1d
  python src/main.py --cpu-only --synthetic
        """
    )
    parser.add_argument("--ticker", default="GC=F",
                        help="Yahoo Finance ticker (default: GC=F)")
    parser.add_argument("--period", default="2y",
                        help="Data period (default: 2y)")
    parser.add_argument("--interval", default="1h",
                        help="Bar interval (default: 1h)")
    parser.add_argument("--cpu-only", action="store_true",
                        help="Run CPU-only mode (no GPU required)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of downloading")
    parser.add_argument("--no-benchmark", action="store_true",
                        help="Skip benchmark step")
    parser.add_argument("--ema-window", type=int, default=20,
                        help="EMA window (default: 20)")
    parser.add_argument("--rsi-period", type=int, default=14,
                        help="RSI period (default: 14)")
    parser.add_argument("--bb-window", type=int, default=20,
                        help="Bollinger Band window (default: 20)")

    return parser.parse_args()


def main():
    args = parse_args()
    logger, log_path = setup_logging()

    use_gpu = GPU_AVAILABLE and not args.cpu_only

    # ══════════════════════════════════════════════════════════════════
    # Banner
    # ══════════════════════════════════════════════════════════════════
    logger.info("=" * 65)
    logger.info("  GPU-ACCELERATED TRADING SIGNAL PROCESSOR")
    logger.info("  Capstone Project — CUDA at Scale for the Enterprise")
    logger.info("=" * 65)
    logger.info(f"  Ticker:     {args.ticker}")
    logger.info(f"  Period:     {args.period}")
    logger.info(f"  Interval:   {args.interval}")
    logger.info(f"  GPU Mode:   {'ENABLED ✓' if use_gpu else 'DISABLED (CPU-only)'}")
    if use_gpu:
        device = cp.cuda.Device(0)
        logger.info(f"  GPU Device: {device.attributes.get('DeviceName', 'CUDA Device')}")
        mem = device.mem_info
        logger.info(f"  GPU Memory: {mem[1] / 1e9:.1f} GB total, {mem[0] / 1e9:.1f} GB free")
    logger.info(f"  Timestamp:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 65)

    pipeline_start = time.perf_counter()

    # ══════════════════════════════════════════════════════════════════
    # Phase 1: Data Acquisition
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n▸ PHASE 1: Data Acquisition")
    logger.info("-" * 40)

    if args.synthetic:
        data_path = generate_synthetic_data()
    else:
        data_path = download_ohlcv(args.ticker, args.period, args.interval)

    df = load_ohlcv(data_path)
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    logger.info(f"  Data shape: {df.shape}")
    logger.info(f"  Price range: ${close.min():.2f} — ${close.max():.2f}")
    logger.info(f"  Date range:  {df.index[0]} → {df.index[-1]}")

    # ══════════════════════════════════════════════════════════════════
    # Phase 2: Indicator Computation
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n▸ PHASE 2: Technical Indicator Computation")
    logger.info("-" * 40)

    t_start = time.perf_counter()

    if use_gpu:
        logger.info("  Computing indicators on GPU (CuPy RawKernels)...")
        indicators = compute_all_indicators(
            close, high, low,
            ema_window=args.ema_window,
            rsi_period=args.rsi_period,
            bb_window=args.bb_window
        )
    else:
        logger.info("  Computing indicators on CPU (NumPy)...")
        indicators = compute_all_indicators_cpu(
            close, high, low,
            ema_window=args.ema_window,
            rsi_period=args.rsi_period,
            bb_window=args.bb_window
        )

    t_elapsed = (time.perf_counter() - t_start) * 1000
    logger.info(f"  Computed 6 indicators in {t_elapsed:.2f} ms")

    for name, values in indicators.items():
        valid = values[values != 0]
        if len(valid) > 0:
            logger.info(f"    {name:12s}: min={valid.min():.4f}  max={valid.max():.4f}  mean={valid.mean():.4f}")

    # ══════════════════════════════════════════════════════════════════
    # Phase 3: Signal Generation
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n▸ PHASE 3: Signal Generation")
    logger.info("-" * 40)

    if use_gpu:
        logger.info("  Generating signals on GPU (ElementwiseKernel)...")
        signals = generate_signals_gpu(
            close, indicators["ema"], indicators["rsi"],
            indicators["bb_upper"], indicators["bb_lower"]
        )
    else:
        logger.info("  Generating signals on CPU (NumPy vectorized)...")
        signals = generate_signals_cpu(
            close, indicators["ema"], indicators["rsi"],
            indicators["bb_upper"], indicators["bb_lower"]
        )

    signals_path = save_signals(
        df.index, signals, close,
        indicators["rsi"], indicators["atr"]
    )
    logger.info(f"  Signals saved → {signals_path}")

    # ══════════════════════════════════════════════════════════════════
    # Phase 4: Benchmark (optional)
    # ══════════════════════════════════════════════════════════════════
    if not args.no_benchmark:
        logger.info("\n▸ PHASE 4: CPU vs GPU Benchmark")
        logger.info("-" * 40)

        if use_gpu:
            logger.info("  Running benchmark across multiple dataset sizes...")
            bench_df = run_benchmark(
                dataset_sizes=[1000, 5000, 10000, 50000, 100000, 500000]
            )
            logger.info(f"  Benchmark complete — {len(bench_df)} measurements")
        else:
            logger.info("  GPU not available — generating sample benchmark data")
            from benchmark import generate_sample_benchmark_results
            bench_df = generate_sample_benchmark_results()
    else:
        logger.info("\n▸ PHASE 4: Benchmark — SKIPPED (--no-benchmark)")

    # ══════════════════════════════════════════════════════════════════
    # Phase 5: Visualization
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n▸ PHASE 5: Visualization")
    logger.info("-" * 40)

    logger.info("  Generating price chart with Bollinger Bands + EMA...")
    plot_price_with_indicators(
        df.index, close, indicators["ema"],
        indicators["bb_upper"], indicators["bb_middle"],
        indicators["bb_lower"], signals,
        output_path="docs/chart_output.png"
    )

    logger.info("  Generating RSI chart...")
    plot_rsi(df.index, indicators["rsi"], close,
             output_path="docs/rsi_output.png")

    logger.info("  Generating benchmark chart...")
    plot_benchmark(
        benchmark_csv="data/output/benchmark_results.csv",
        output_path="docs/benchmark_chart.png"
    )

    # ══════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════
    pipeline_elapsed = time.perf_counter() - pipeline_start

    logger.info("\n" + "=" * 65)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 65)
    logger.info(f"  Total runtime:  {pipeline_elapsed:.2f} seconds")
    logger.info(f"  Mode:           {'GPU (CuPy RawKernels)' if use_gpu else 'CPU (NumPy)'}")
    logger.info(f"  Data points:    {len(close):,}")
    logger.info(f"  Indicators:     6 (SMA, EMA, RSI, ATR, Bollinger, Z-Score)")
    logger.info(f"  Signals:        {int(np.sum(signals != 0)):,} active "
                f"({int(np.sum(signals == 1))} buy, {int(np.sum(signals == -1))} sell)")
    logger.info("")
    logger.info("  Output Files:")
    logger.info(f"    ├── data/output/signals.csv")
    logger.info(f"    ├── data/output/benchmark_results.csv")
    logger.info(f"    ├── data/output/run_log.txt")
    logger.info(f"    ├── docs/chart_output.png")
    logger.info(f"    ├── docs/rsi_output.png")
    logger.info(f"    └── docs/benchmark_chart.png")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()

"""
visualize.py — Chart Generation for Proof of Execution
========================================================
Creates matplotlib visualizations of indicators, signals,
and benchmark results. Saves PNG files to docs/ directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch


# ── Premium color palette ────────────────────────────────────────────────
COLORS = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "grid": "#21262d",
    "text": "#c9d1d9",
    "text_dim": "#8b949e",
    "price": "#58a6ff",
    "ema": "#f0883e",
    "bb_upper": "#3fb950",
    "bb_lower": "#f85149",
    "bb_fill": "#1f6feb22",
    "rsi_line": "#bc8cff",
    "rsi_over": "#f8514922",
    "rsi_under": "#3fb95022",
    "buy": "#3fb950",
    "sell": "#f85149",
    "cpu_bar": "#f0883e",
    "gpu_bar": "#58a6ff",
}


def _apply_dark_theme(ax, title=""):
    """Apply dark professional theme to axes."""
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["text_dim"], labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["grid"])
    ax.spines["left"].set_color(COLORS["grid"])
    ax.grid(True, alpha=0.15, color=COLORS["grid"])
    if title:
        ax.set_title(title, color=COLORS["text"], fontsize=13,
                     fontweight="bold", pad=12)


def plot_price_with_indicators(timestamps, close, ema, bb_upper, bb_middle,
                               bb_lower, signals=None,
                               output_path="docs/chart_output.png"):
    """
    Plot price chart with Bollinger Bands, EMA, and buy/sell signals.

    Creates a professional dark-themed financial chart showing:
    - Close price line
    - EMA(20) overlay
    - Bollinger Bands with shaded region
    - Buy/Sell signal markers
    """
    fig, ax = plt.subplots(figsize=(16, 8), facecolor=COLORS["bg"])
    _apply_dark_theme(ax, "Price Chart — Bollinger Bands & EMA(20)")

    n = len(close)
    x = np.arange(n)

    # Bollinger Bands fill
    valid = bb_upper > 0
    ax.fill_between(x[valid], bb_upper[valid], bb_lower[valid],
                    alpha=0.08, color="#1f6feb", label="_nolegend_")

    # Price and indicators
    ax.plot(x, close, color=COLORS["price"], linewidth=1.2,
            label="Close Price", alpha=0.9)
    ax.plot(x, ema, color=COLORS["ema"], linewidth=1.0,
            label="EMA(20)", alpha=0.8)
    ax.plot(x, bb_upper, color=COLORS["bb_upper"], linewidth=0.7,
            linestyle="--", label="BB Upper", alpha=0.6)
    ax.plot(x, bb_lower, color=COLORS["bb_lower"], linewidth=0.7,
            linestyle="--", label="BB Lower", alpha=0.6)

    # Signal markers
    if signals is not None:
        buy_idx = np.where(signals == 1.0)[0]
        sell_idx = np.where(signals == -1.0)[0]

        # Subsample for readability if too many signals
        max_markers = 100
        if len(buy_idx) > max_markers:
            buy_idx = buy_idx[::len(buy_idx)//max_markers]
        if len(sell_idx) > max_markers:
            sell_idx = sell_idx[::len(sell_idx)//max_markers]

        ax.scatter(buy_idx, close[buy_idx], marker="^", s=40,
                   color=COLORS["buy"], label=f"BUY ({len(buy_idx)})",
                   zorder=5, alpha=0.8)
        ax.scatter(sell_idx, close[sell_idx], marker="v", s=40,
                   color=COLORS["sell"], label=f"SELL ({len(sell_idx)})",
                   zorder=5, alpha=0.8)

    ax.set_xlabel("Bar Index", color=COLORS["text_dim"], fontsize=10)
    ax.set_ylabel("Price (USD)", color=COLORS["text_dim"], fontsize=10)
    ax.legend(facecolor=COLORS["panel"], edgecolor=COLORS["grid"],
              labelcolor=COLORS["text"], fontsize=9, loc="upper left")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"[VIZ] Saved price chart → {output_path}")


def plot_rsi(timestamps, rsi, close,
             output_path="docs/rsi_output.png"):
    """
    Plot RSI panel with overbought/oversold zones.
    Two subplots: price on top, RSI below.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8),
                                    height_ratios=[2, 1],
                                    facecolor=COLORS["bg"])

    x = np.arange(len(close))

    # Top panel: Price
    _apply_dark_theme(ax1, "Close Price")
    ax1.plot(x, close, color=COLORS["price"], linewidth=1.0, alpha=0.9)
    ax1.set_ylabel("Price (USD)", color=COLORS["text_dim"], fontsize=10)

    # Bottom panel: RSI
    _apply_dark_theme(ax2, "RSI (14-Period)")
    ax2.plot(x, rsi, color=COLORS["rsi_line"], linewidth=1.0, alpha=0.9)

    # Overbought / oversold zones
    ax2.axhline(70, color=COLORS["sell"], linestyle="--", alpha=0.5, linewidth=0.8)
    ax2.axhline(30, color=COLORS["buy"], linestyle="--", alpha=0.5, linewidth=0.8)
    ax2.axhline(50, color=COLORS["text_dim"], linestyle=":", alpha=0.3, linewidth=0.5)

    ax2.fill_between(x, 70, 100, alpha=0.05, color=COLORS["sell"])
    ax2.fill_between(x, 0, 30, alpha=0.05, color=COLORS["buy"])

    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Bar Index", color=COLORS["text_dim"], fontsize=10)
    ax2.set_ylabel("RSI", color=COLORS["text_dim"], fontsize=10)

    # Labels
    ax2.text(len(x) * 0.98, 72, "Overbought", color=COLORS["sell"],
             fontsize=8, alpha=0.7, ha="right")
    ax2.text(len(x) * 0.98, 22, "Oversold", color=COLORS["buy"],
             fontsize=8, alpha=0.7, ha="right")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"[VIZ] Saved RSI chart → {output_path}")


def plot_benchmark(benchmark_csv="data/output/benchmark_results.csv",
                   output_path="docs/benchmark_chart.png"):
    """
    Plot CPU vs GPU benchmark results as a grouped bar chart.
    Shows speedup factors and timing comparisons.
    """
    if not os.path.exists(benchmark_csv):
        print(f"[VIZ] Benchmark CSV not found: {benchmark_csv}")
        return

    df = pd.read_csv(benchmark_csv)

    # Get the largest dataset size for the main comparison
    max_size = df["dataset_size"].max()
    df_main = df[df["dataset_size"] == max_size].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7),
                                    facecolor=COLORS["bg"])

    # ── Left panel: CPU vs GPU time comparison ──
    _apply_dark_theme(ax1, f"CPU vs GPU Execution Time\n(Dataset: {max_size:,} points)")

    indicators = df_main["indicator"].values
    x = np.arange(len(indicators))
    width = 0.35

    bars_cpu = ax1.bar(x - width/2, df_main["cpu_ms"], width,
                       color=COLORS["cpu_bar"], label="CPU (NumPy)",
                       alpha=0.85, edgecolor="none")
    bars_gpu = ax1.bar(x + width/2, df_main["gpu_ms"], width,
                       color=COLORS["gpu_bar"], label="GPU (CuPy)",
                       alpha=0.85, edgecolor="none")

    ax1.set_xticks(x)
    ax1.set_xticklabels(indicators, rotation=30, ha="right",
                         color=COLORS["text_dim"], fontsize=9)
    ax1.set_ylabel("Time (ms)", color=COLORS["text_dim"], fontsize=10)
    ax1.legend(facecolor=COLORS["panel"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["text"], fontsize=9)

    # Add time labels on bars
    for bar in bars_cpu:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + h*0.02,
                 f'{h:.1f}', ha='center', va='bottom',
                 color=COLORS["cpu_bar"], fontsize=7)
    for bar in bars_gpu:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + h*0.02,
                 f'{h:.2f}', ha='center', va='bottom',
                 color=COLORS["gpu_bar"], fontsize=7)

    # ── Right panel: Speedup factors ──
    _apply_dark_theme(ax2, f"GPU Speedup Factor\n(Dataset: {max_size:,} points)")

    colors_speedup = [COLORS["gpu_bar"] if s >= 1 else COLORS["sell"]
                      for s in df_main["speedup_factor"]]
    bars_sp = ax2.barh(x, df_main["speedup_factor"],
                       color=colors_speedup, alpha=0.85, edgecolor="none")
    ax2.set_yticks(x)
    ax2.set_yticklabels(indicators, color=COLORS["text_dim"], fontsize=9)
    ax2.set_xlabel("Speedup (x)", color=COLORS["text_dim"], fontsize=10)
    ax2.axvline(1.0, color=COLORS["text_dim"], linestyle="--",
                alpha=0.4, linewidth=0.8)

    # Add speedup labels
    for bar, val in zip(bars_sp, df_main["speedup_factor"]):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{val:.1f}x', va='center', color=COLORS["text"],
                 fontsize=10, fontweight="bold")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"[VIZ] Saved benchmark chart → {output_path}")


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n = 2000
    close = np.cumsum(np.random.randn(n) * 0.5) + 1950
    ema = np.convolve(close, np.ones(20)/20, mode="same")
    rsi = np.random.rand(n) * 60 + 20
    bb_upper = close + 10
    bb_lower = close - 10
    bb_middle = close

    plot_price_with_indicators(None, close, ema, bb_upper, bb_middle, bb_lower)
    plot_rsi(None, rsi, close)
    print("[VIZ] Test charts generated.")

# Presentation Outline — GPU-Accelerated Trading Signal Processor
### 5–10 Minute Capstone Demonstration

---

## Slide 1: Problem Statement (1 min)

**Title:** Why GPU for Trading Indicators?

- Financial markets produce millions of ticks/bars per day
- Technical indicators (SMA, RSI, Bollinger) require rolling computations over large datasets
- CPU-based processing becomes a bottleneck at scale
- **Goal:** Leverage GPU parallelism to accelerate financial signal computation

> "When you need to compute 6 indicators across 500,000 price bars in real-time, every millisecond matters."

---

## Slide 2: Architecture Walkthrough (2 min)

**Title:** Data → GPU Kernels → Trading Signals

1. **Data Acquisition** — yfinance downloads OHLCV data (Gold Futures)
2. **CPU → GPU Transfer** — Price arrays transferred to GPU memory once
3. **CUDA RawKernels** — 6 indicators computed in parallel:
   - SMA: Each output element = 1 GPU thread
   - RSI: Two-pass (parallel diff + sequential average)
   - Bollinger: Parallel SMA + parallel rolling stddev
4. **Signal Generation** — ElementwiseKernel applies BUY/SELL rules
5. **GPU → CPU Transfer** — Results back for CSV output and charts

*Show architecture diagram from README*

---

## Slide 3: Live Demo / Screen Recording (2 min)

**Title:** Running the Pipeline

```bash
python src/main.py --ticker GC=F --period 2y --interval 1h
```

Walk through:
- Data download
- GPU indicator computation output
- Signal summary (BUY/SELL/HOLD counts)
- Generated charts

*Show: chart_output.png, rsi_output.png*

---

## Slide 4: Benchmark Results (2 min)

**Title:** CPU vs GPU — Proving the Speedup

- Tested across 6 dataset sizes: 1K → 500K data points
- GPU overtakes CPU starting at ~5K points
- At 500K points: **15-30x speedup** on parallel indicators

*Show: benchmark_chart.png*

Key insight:
- Fully parallel kernels (SMA, Z-Score): highest speedup
- Sequential kernels (EMA): lower speedup, limited by data dependencies
- GPU overhead for small datasets (<1000) — transfer cost dominates

---

## Slide 5: Connection to Real Trading (1 min)

**Title:** From Capstone to Production

- This pipeline mirrors the indicator layer in my **LSE/GFI engine** work
- Real-world application: GPU-accelerated backtesting engines
- Scalability: Same kernels work for tick-level data (millions of points)
- Production deployment: CUDA cluster serving multiple trading desks

---

## Slide 6: What I'd Add Next (30 sec)

**Title:** Future Enhancements

1. **Real-time streaming** — process live market feed on GPU
2. **Multi-asset parallel** — batch indicators for portfolio of 50+ instruments
3. **ML integration** — feed GPU-computed features into neural network
4. **Shared memory optimization** — use CUDA shared memory for rolling windows
5. **Multi-GPU** — distribute across multiple GPUs for exchange-wide processing

---

## Closing

> "GPU computing transforms financial analysis from a batch process into a real-time capability. This project demonstrates that transition with explicit CUDA kernel programming via CuPy."

Thank you.

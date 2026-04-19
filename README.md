# ARRO — Agentic Resource & Runtime Orchestrator

```text
      █████╗ ██████╗ ██████╗  ██████╗
    ██╔══██╗██╔══██╗██╔══██╗██╔═══██╗
    ███████║██████╔╝██████╔╝██║   ██║
    ██╔══██║██╔══██╗██╔══██╗██║   ██║
    ██║  ██║██║  ██║██║  ██║╚██████╔╝
    ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝

    Agentic Resource & Runtime Orchestrator
    Powered by sktime-mcp | ESoC 2026
```

> Hardware-aware, statistically verified agentic forecasting built on sktime-mcp

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![sktime](https://img.shields.io/badge/built%20on-sktime-orange)](https://github.com/sktime/sktime)
[![sktime-mcp](https://img.shields.io/badge/powered%20by-sktime--mcp-green)](https://github.com/sktime/sktime-mcp)
[![ESoC 2026](https://img.shields.io/badge/ESoC-2026-purple)](https://github.com/european-summer-of-code/esoc2026)
[![License: Apache--2.0](https://img.shields.io/badge/License-Apache--2.0-yellow)](LICENSE)

---

## What is ARRO?

Most agentic forecasting systems assume the user has unlimited compute.
They recommend NHiTS to a CPU-only laptop user - and it crashes.

**ARRO solves this.**

ARRO is an LLM-powered agentic forecasting system that:

1. **Detects your hardware** - CPU cores, RAM, GPU availability
2. **Profiles your time series** - seasonality, trend, structural breaks
3. **Selects only models you can actually run** - filtered by hardware tier
4. **Evaluates them in parallel** - temporal cross-validation, MASE + sMAPE
5. **Verifies the result** - statistical quality check via Ljung-Box
6. **Returns the best pipeline** - with full reasoning trace and copy-paste code

The core principle:
> A production-grade agent must understand the physical environment
> it runs in before recommending anything.

---

## Demo Videos

### Terminal: Full Agent Run
[![Terminal Full Agent Run](https://img.youtube.com/vi/nWs4gz0JE2Y/hqdefault.jpg)](https://youtu.be/nWs4gz0JE2Y)

*Complete 6-step pipeline, all tool calls visible*

### Terminal: Chat Interface
[![Terminal Chat Interface](https://img.youtube.com/vi/ThiDzracLaM/hqdefault.jpg)](https://youtube.com/shorts/ThiDzracLaM?feature=share)

*User conversation in plain English*

### Web UI: Dashboard
[![Web UI Dashboard](https://img.youtube.com/vi/YEuiAnwCjdU/hqdefault.jpg)](https://youtube.com/shorts/YEuiAnwCjdU?feature=share)

*Visual dashboard, forecast chart, results table*

### Web UI: Backend Visuals
[![Web UI Backend Visuals](https://img.youtube.com/vi/VE8bwAekjak/hqdefault.jpg)](https://youtube.com/shorts/VE8bwAekjak?feature=share)

*Browser run with backend flow*

### Custom Dataset Terminal Test
[![Custom Dataset Terminal Test](https://img.youtube.com/vi/VRVO25dGKGc/hqdefault.jpg)](https://youtube.com/shorts/VRVO25dGKGc?feature=share)

*Run on uploaded/custom dataset*

---

## Screenshots

### Web Dashboard
![ARRO Web Dashboard](images/dashboard.png)

*Hardware card, data profile, winner result - all populated after one click*

### Forecast Chart
![Forecast Chart](images/forecast_chart.png)

*Historical data + 12-month forecast + 80% and 95% prediction intervals*

### Terminal Chat
![Terminal Chat](images/terminal_chat.png)

*User types plain English - ARRO handles everything*

### GPU vs CPU Comparison
![GPU Comparison](images/gpu_comparison.png)

*Same data, different hardware - different optimal pipeline*

---

## Hardware-Aware Model Tiers

This is ARRO's unique contribution. No other agentic forecaster does this.

| Your Hardware | Models Available |
|---|---|
| CPU only, <8GB RAM | ARIMA, ETS, Theta, NaiveForecaster |
| CPU, 8GB+ RAM, 4+ cores | + LightGBM, XGBoost reduction |
| GPU available | + NHiTS, TFT, PatchTST, TimesNet |

The agent **explains** why it chose each model and what it skipped.

---

## Architecture

```text
USER: dataset + plain English goal
                     ↓
┌─────────────────────────────────────┐
│  LAYER 1: Environment Audit         │
│  detect_hardware_tool()             │
│  → CPU cores, RAM, GPU detection    │
│  → tier: lightweight | ml | dl      │
│  → cached via platformdirs          │
│  Performance: 200ms → 1ms repeat    │
└──────────────┬──────────────────────┘
                      ↓
┌─────────────────────────────────────┐
│  LAYER 2: Data Intelligence         │
│  extract_ts_metadata()              │
│  detect_seasonality() - FFT-ACF     │
│  check_structural_break() - CUSUM   │
│  → complete series profile for LLM  │
└──────────────┬──────────────────────┘
                      ↓
┌─────────────────────────────────────┐
│  LAYER 3: Hardware-Constrained Plan │
│  Pre-built tier index (0.3ms lookup)│
│  LLM selects candidates by tier     │
│  LLM explains selection in English  │
└──────────────┬──────────────────────┘
                      ↓
┌─────────────────────────────────────┐
│  LAYER 4: Resilient Evaluation      │
│  ThreadPoolExecutor - parallel      │
│  Sequential ~9s → Parallel ~3.5s    │
│  OOM/Timeout → Correction Hints     │
│  Metrics: MASE + sMAPE + MAE        │
└──────────────┬──────────────────────┘
                      ↓
┌─────────────────────────────────────┐
│  LAYER 5: Statistical Verification  │
│  Ljung-Box residual test            │
│  MASE sanity check                  │
│  sMAPE range check                  │
│  FAIL → Refinement Loop (max 2x)    │
└──────────────┬──────────────────────┘
                      ↓
┌─────────────────────────────────────┐
│  LAYER 6: Output + Reasoning Trace  │
│  Winner + MASE + sMAPE              │
│  Hardware explanation               │
│  Statistical verdict                │
│  Reproducible sktime code           │
│  Full JSON reasoning trace          │
└─────────────────────────────────────┘
```

---

## Performance Improvements

| Component | Before | After | Improvement |
|-----------|--------|-------|-------------|
| Hardware detection (repeat calls) | ~200ms | ~1ms | 200x via platformdirs cache |
| Registry candidate lookup | ~196ms | ~0.3ms | 650x via pre-built tier index |
| 3-candidate evaluation | ~9s sequential | ~3.5s parallel | 2.5x via ThreadPoolExecutor |
| Async job completion (sktime-mcp) | 0% broken | 100% fixed | Infinity via PR #243 |

---

## Quick Start

### Install

```bash
git clone https://github.com/harsh2025-sketch/arro
cd arro
pip install -r requirements.txt
```

### Run

```bash
# Full terminal agent
python demo.py --dataset airline --horizon 12

# Conversational chat (recommended for demo)
python chat_demo.py

# Web UI
streamlit run app.py

# GPU simulation demo
python examples/gpu_demo.py

# CPU only demo
python examples/cpu_demo.py
```

### Chat Commands

Once inside `chat_demo.py`:

```
forecast my retail sales for next 6 months
forecast airline data 12 months ahead
what if i had a gpu?
why was NHiTS skipped?
show me the code
which model won?
exit
```

---

## Demo Datasets

| Dataset | Description | Length | Use |
|---------|-------------|--------|-----|
| `airline` | Monthly airline passengers 1949-1960 | 144 obs | Built-in sktime |
| `retail_sales` | Monthly retail sales 2022-2024 | 36 obs | Custom - `data/retail_sales.csv` |

---

## New MCP Tools

ARRO adds 3 new tools to the sktime-mcp ecosystem:

### `detect_hardware_tool`
```python
detect_hardware_tool() -> {
   "os": "Windows",
   "cpu_cores": 6,
   "ram_gb": 7.65,
   "gpu_available": false,
   "gpu_name": null,
   "recommended_tier": "lightweight",
   "reason": "Resource-constrained. Lightweight models recommended.",
   "cached": true,
   "detection_ms": 1.2
}
```

### `verify_forecast_quality_tool`
```python
verify_forecast_quality_tool(y_train, y_test, y_pred) -> {
   "ljung_box_passed": true,
   "mase_sanity": "normal",
   "smape_range": "normal",
   "verdict": "PASS",
   "hint": "Forecast is acceptable for deployment."
}
```

### `get_reasoning_trace_tool`
```python
get_reasoning_trace_tool() -> {
   "steps": [...],
   "winner": "AutoARIMA",
   "hardware_note": "On GPU, NHiTS would also be evaluated.",
   "reproducible_code": "..."
}
```

---

## How Ollama Fits In

Ollama (local LLM) handles reasoning only. All computation is pure Python.

| Step | Who does it |
|------|-------------|
| Hardware detection | psutil - pure Python |
| Seasonality detection | numpy FFT + statsmodels |
| Model evaluation | sktime temporal CV |
| Statistical verification | statsmodels Ljung-Box |
| Planning explanation | Ollama LLM |
| Result reflection | Ollama LLM |
| Intent parsing (chat) | Ollama LLM |

**Ollama is optional.** If not running, ARRO uses rule-based fallbacks and still works fully.

---

## Project Structure

```text
arro/
├── README.md
├── requirements.txt
├── demo.py                  ← terminal full agent
├── chat_demo.py             ← conversational chat
├── app.py                   ← streamlit web UI
│
├── tools/
│   ├── detect_hardware.py   ← NEW MCP tool
│   ├── ts_diagnostics.py    ← seasonality + break detection
│   ├── model_registry.py    ← hardware tier mapping
│   ├── evaluator.py         ← parallel temporal CV
│   └── verify_quality.py    ← statistical verification
│
├── agent/
│   ├── loop.py              ← main orchestration
│   ├── chat_agent.py        ← conversational agent
│   ├── prompts.py           ← all LLM prompts
│   └── ollama_client.py     ← Ollama HTTP client
│
├── utils/
│   ├── ascii_art.py         ← terminal visual output
│   └── trace.py             ← reasoning trace logger
│
├── data/
│   └── retail_sales.csv     ← custom demo dataset
│
├── images/
│   ├── dashboard.png
│   ├── forecast_chart.png
│   ├── terminal_chat.png
│   └── gpu_comparison.png
│
└── examples/
      ├── cpu_demo.py          ← CPU-only simulation
      └── gpu_demo.py          ← GPU simulation (mock)
```

---

## ESoC 2026 - sktime Agentic Track

This project is built for ESoC 2026 as a companion to sktime-mcp.

**Related contributions:**

- **PR #243** on sktime-mcp - 3 confirmed bug fixes:
   - [#220](https://github.com/sktime/sktime-mcp/issues/220) PandasAdapter dead code (`_detect_time_column` never called)
   - [#221](https://github.com/sktime/sktime-mcp/issues/221) Negative limit not validated (flooded LLM context)
   - [#222](https://github.com/sktime/sktime-mcp/issues/222) Async jobs pending forever (broken event loop)

**Addresses the sktime-mcp vision:**
> *"production grade performance for fitting and inferencing
> on real world datasets using an LLM"*
>
> - @Shashankss1205, sktime Discord, April 11, 2026

Hardware-awareness is the missing layer between prototype and production.

---

## Requirements

```
Python 3.9+
sktime
statsmodels
psutil
platformdirs
streamlit
plotly
requests
pandas
numpy
rich
ollama (optional - https://ollama.ai)
```

---

## License

Apache License 2.0

Attribution retention is required:
- Keep the original copyright notice
- Keep the `NOTICE` file attribution
- State significant changes when distributing modified versions

---

## Author

**harsh2025-sketch**
ESoC 2026 Applicant - sktime agentic track
GitHub: [@harsh2025-sketch](https://github.com/harsh2025-sketch)

---

*Built with sktime-mcp | ESoC 2026*

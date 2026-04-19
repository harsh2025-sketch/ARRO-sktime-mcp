"""Time-series diagnostics used by ARRO planning and verification."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _safe_series(y: pd.Series) -> pd.Series:
    """Normalize input series into clean float series."""
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    return pd.to_numeric(y, errors="coerce")


def extract_metadata(y: pd.Series) -> Dict[str, Any]:
    """Extract core metadata and trend characteristics from a time series."""
    try:
        s = _safe_series(y)
        n = int(len(s))
        missing_count = int(s.isna().sum())
        missing_pct = float((missing_count / n) * 100.0) if n else 0.0

        # Infer frequency with robust handling for PeriodIndex and DatetimeIndex.
        frequency = None
        try:
            if hasattr(s.index, "freq") and s.index.freq is not None:
                frequency = str(s.index.freq)
            elif hasattr(s.index, "freqstr") and s.index.freqstr is not None:
                frequency = str(s.index.freqstr)
            elif isinstance(s.index, (pd.DatetimeIndex, pd.PeriodIndex, pd.TimedeltaIndex)):
                inferred = pd.infer_freq(s.index)
                frequency = str(inferred) if inferred is not None else None
        except Exception:
            frequency = None

        clean = s.dropna()
        mean_val = float(clean.mean()) if len(clean) else 0.0
        std_val = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
        min_val = float(clean.min()) if len(clean) else 0.0
        max_val = float(clean.max()) if len(clean) else 0.0

        # Trend: compare first/last third means with a 10% margin.
        if len(clean) >= 3:
            third = max(1, len(clean) // 3)
            first_mean = float(clean.iloc[:third].mean())
            last_mean = float(clean.iloc[-third:].mean())
            baseline = max(abs(first_mean), 1e-9)
            pct_change = (last_mean - first_mean) / baseline
            if pct_change > 0.10:
                trend = "upward"
            elif pct_change < -0.10:
                trend = "downward"
            else:
                trend = "flat"
        else:
            trend = "flat"

        return {
            "length": n,
            "frequency": frequency,
            "missing_count": missing_count,
            "missing_pct": round(missing_pct, 3),
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "min": round(min_val, 6),
            "max": round(max_val, 6),
            "trend": trend,
            "index_type": type(s.index).__name__,
        }
    except Exception as e:
        return {
            "length": 0,
            "frequency": None,
            "missing_count": 0,
            "missing_pct": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "trend": "flat",
            "index_type": "unknown",
            "error": str(e)[:120],
        }


def _autocorrelation_fft(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute normalized autocorrelation via FFT."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.array([])

    x = x - np.mean(x)
    var = np.var(x)
    if var <= 1e-12:
        return np.zeros(max_lag + 1)

    # Zero-padding improves circular-convolution behavior for ACF.
    fft_len = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, n=fft_len)
    acov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_len)[: n]
    acf = acov / acov[0]

    upper = min(max_lag + 1, len(acf))
    return acf[:upper]


def detect_seasonality(y: pd.Series) -> Dict[str, Any]:
    """Detect seasonality using adaptive detrending and FFT-ACF scoring."""
    try:
        s = _safe_series(y).dropna()
        n = len(s)
        if n < 8:
            return {
                "is_seasonal": False,
                "period": None,
                "strength": 0.0,
                "seasonality_class": "none",
                "confidence": "low",
                "candidates": [],
                "method": "autocorrelation_detrended_fft",
                "next_action_hint": "Series too short for reliable seasonality detection.",
            }

        original = s.to_numpy(dtype=float)
        diff = np.diff(original)

        # Adaptive detrending: choose differenced series only when it reduces variance.
        if len(diff) > 2 and float(np.var(diff)) < float(np.var(original)):
            signal = diff
        else:
            signal = original

        candidate_periods = [4, 6, 7, 12, 24, 52]
        max_period = min(max(candidate_periods), max(1, len(signal) - 1))
        acf = _autocorrelation_fft(signal, max_lag=max_period)

        threshold = max(1.96 / math.sqrt(max(n, 1)), 0.2)

        scored: List[Dict[str, Any]] = []
        for p in candidate_periods:
            if p < len(acf):
                corr = float(acf[p])
                scored.append({"period": int(p), "correlation": round(corr, 6)})

        if not scored:
            return {
                "is_seasonal": False,
                "period": None,
                "strength": 0.0,
                "seasonality_class": "none",
                "confidence": "low",
                "candidates": [],
                "method": "autocorrelation_detrended_fft",
                "next_action_hint": "No valid candidate periods for this series length.",
            }

        best = max(scored, key=lambda d: d["correlation"])
        strength = float(best["correlation"])
        is_seasonal = strength >= threshold

        if not is_seasonal:
            seasonality_class = "none"
            confidence = "low"
            period = None
            next_hint = "Use non-seasonal candidate models first."
        else:
            period = int(best["period"])
            if strength >= 0.6:
                seasonality_class = "strong"
                confidence = "high"
            elif strength >= 0.35:
                seasonality_class = "moderate"
                confidence = "medium"
            else:
                seasonality_class = "weak"
                confidence = "low"
            next_hint = f"Prioritize seasonal models with period {period}."

        return {
            "is_seasonal": bool(is_seasonal),
            "period": period,
            "strength": round(strength, 6),
            "seasonality_class": seasonality_class,
            "confidence": confidence,
            "candidates": scored,
            "method": "autocorrelation_detrended_fft",
            "next_action_hint": next_hint,
        }
    except Exception as e:
        return {
            "is_seasonal": False,
            "period": None,
            "strength": 0.0,
            "seasonality_class": "none",
            "confidence": "low",
            "candidates": [],
            "method": "autocorrelation_detrended_fft",
            "next_action_hint": "Detection failed. Continue with robust non-seasonal defaults.",
            "error": str(e)[:120],
        }


def check_structural_break(y: pd.Series) -> Dict[str, Any]:
    """Detect structural break using a CUSUM-style statistic."""
    try:
        s = _safe_series(y).dropna()
        n = len(s)
        if n < 5:
            return {
                "break_detected": False,
                "location": None,
                "location_fraction": None,
                "confidence": 0.0,
                "test_stat": 0.0,
                "threshold": 0.0,
                "next_action_hint": "Series too short for structural break analysis.",
            }

        x = s.to_numpy(dtype=float)
        centered = x - float(np.mean(x))
        cusum = np.cumsum(centered)

        abs_cusum = np.abs(cusum)
        break_idx = int(np.argmax(abs_cusum))

        std = float(np.std(x, ddof=1)) if n > 1 else 0.0
        denom = max(std * math.sqrt(n), 1e-12)
        test_stat = float(np.max(abs_cusum) / denom)
        threshold = float(1.358 * (1.0 + 0.1 * math.log(n)))

        detected = bool(test_stat > threshold)
        location_fraction = float(break_idx / n)
        confidence = float(min(1.0, max(0.0, test_stat / max(threshold, 1e-9))))

        # Mitigate known CUSUM midpoint false positives for trend-like series.
        slope = float(np.polyfit(np.arange(n), x, 1)[0]) if n >= 3 else 0.0
        if detected and 0.45 <= location_fraction <= 0.55 and abs(slope) > 1e-9:
            detected = False
            confidence = min(confidence, 0.5)
            hint = (
                "No genuine break detected. Midpoint CUSUM peak is consistent "
                "with trend rather than regime change."
            )
        elif detected:
            hint = "Consider robust models or split-train strategy around detected break."
        else:
            hint = "No major break detected. Use full history for fitting."

        return {
            "break_detected": detected,
            "location": break_idx if detected else None,
            "location_fraction": round(location_fraction, 6) if detected else None,
            "confidence": round(confidence, 6),
            "test_stat": round(test_stat, 6),
            "threshold": round(threshold, 6),
            "next_action_hint": hint,
        }
    except Exception as e:
        return {
            "break_detected": False,
            "location": None,
            "location_fraction": None,
            "confidence": 0.0,
            "test_stat": 0.0,
            "threshold": 0.0,
            "next_action_hint": "Structural break detection failed. Proceed with robust defaults.",
            "error": str(e)[:120],
        }

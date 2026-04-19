"""Forecast quality verification for ARRO winning candidate."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError,
    MeanAbsoluteScaledError,
)
from statsmodels.stats.diagnostic import acorr_ljungbox


def verify_forecast_quality(y_train, y_test, y_pred, coverage: float = 0.9) -> Dict[str, Any]:
    """Run statistical checks and return PASS/FAIL verdict with remediation hints."""
    try:
        residuals = np.asarray(y_test.values) - np.asarray(y_pred.values)
        n_test = len(residuals)

        if n_test < 20:
            ljung_box_passed = True
            lb_pvalue = None
            lb_note = "Test skipped: insufficient test points (n<20)"
        else:
            lags = [max(1, min(5, n_test // 4))]
            lb_result = acorr_ljungbox(residuals, lags=lags, return_df=True)
            pvalue = float(lb_result["lb_pvalue"].iloc[0])
            lb_pvalue = round(pvalue, 6)
            ljung_box_passed = bool(pvalue > 0.01)
            lb_note = None

        # Test 2: MASE sanity check against naive-level behavior.
        mase_metric = MeanAbsoluteScaledError()
        mase = float(mase_metric(y_test, y_pred, y_train=y_train))
        if mase > 3.0:
            mase_sanity = "extreme"
        elif mase < 0.05:
            mase_sanity = "suspicious"
        else:
            mase_sanity = "normal"

        # Test 3: sMAPE range check for catastrophic error rates.
        smape_metric = MeanAbsolutePercentageError(symmetric=True)
        smape = float(smape_metric(y_test, y_pred))
        smape_range = "extreme" if smape > 0.5 else "normal"

        fail_reasons = []
        hints = []

        if (n_test >= 20) and (not ljung_box_passed):
            fail_reasons.append("Residuals show significant autocorrelation (Ljung-Box failed).")
            hints.append("Try a model with stronger temporal structure handling.")
        if mase_sanity == "extreme":
            fail_reasons.append("MASE exceeds 3.0, indicating poor out-of-sample accuracy.")
            hints.append("Switch to an alternative candidate with lower validation error.")
        if smape_range == "extreme":
            fail_reasons.append("sMAPE exceeds 50%, indicating model failure.")
            hints.append("Re-evaluate seasonality assumptions and fallback to robust baseline.")
        if mase_sanity == "suspicious":
            hints.append("Investigate data leakage or index alignment due to unusually low MASE.")

        verdict = "FAIL" if fail_reasons else "PASS"

        if verdict == "FAIL":
            reason = " ".join(fail_reasons)
            hint = " ".join(hints) if hints else "Try the next ranked candidate in refinement loop."
            action = "refinement_loop"
        else:
            reason = "All statistical checks passed for forecast quality."
            hint = "Forecast is acceptable for deployment context."
            action = None

        return {
            "verdict": verdict,
            "ljung_box_passed": ljung_box_passed,
            "ljung_box_pvalue": None if lb_pvalue is None else round(lb_pvalue, 6),
            "mase_sanity": mase_sanity,
            "smape_range": smape_range,
            "reason": reason,
            "action": action,
            "hint": hint,
            "ljung_box_note": lb_note,
            "coverage": coverage,
            "mase": round(mase, 6),
            "smape": round(smape, 6),
        }

    except Exception as e:
        return {
            "verdict": "FAIL",
            "ljung_box_passed": False,
            "ljung_box_pvalue": 0.0,
            "mase_sanity": "extreme",
            "smape_range": "extreme",
            "reason": f"Verification failed due to runtime error: {str(e)[:120]}",
            "action": "refinement_loop",
            "hint": "Try the next candidate and re-run verification.",
            "coverage": coverage,
        }

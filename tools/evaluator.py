"""Parallel model evaluation utilities for ARRO."""

from __future__ import annotations

import concurrent.futures
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError,
    MeanAbsoluteScaledError,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning

LAST_ERRORS: List[Dict[str, Any]] = []

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _safe_float(value: Any) -> Optional[float]:
    """Convert metric value to float while preserving None."""
    try:
        return float(value)
    except Exception:
        return None


def _get_estimators() -> Dict[str, Any]:
    """Resolve forecaster estimator classes into a name->class map."""
    from sktime.registry import all_estimators

    estimators: Dict[str, Any] = {}
    rows = all_estimators(estimator_types="forecaster", return_names=True)
    if hasattr(rows, "iterrows"):
        for _, row in rows.iterrows():
            est_name = str(row.get("name"))
            est_cls = row.get("estimator")
            estimators[est_name] = est_cls
    else:
        for item in rows:
            if isinstance(item, tuple) and len(item) >= 2:
                estimators[str(item[0])] = item[1]

    return estimators


def evaluate_single(name: str, y: pd.Series, horizon: int) -> Dict[str, Any]:
    """Evaluate a single forecasting model with temporal split and standard metrics."""
    try:
        y_train, y_test = temporal_train_test_split(y, test_size=horizon)
        fh = ForecastingHorizon(y_test.index, is_relative=False)

        if name == "AutoARIMA":
            from sktime.forecasting.arima import AutoARIMA
            try:
                model = AutoARIMA(seasonal=True, m=12, suppress_warnings=True)
            except TypeError:
                model = AutoARIMA(seasonal=True, sp=12, suppress_warnings=True)
        else:
            estimators = _get_estimators()
            if name not in estimators:
                return {
                    "name": name,
                    "mase": None,
                    "smape_pct": None,
                    "mae": None,
                    "error": f"Estimator not found: {name}",
                    "correction_hint": "Requested model is unavailable in this sktime version.",
                }
            model = estimators[name]()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(y_train)
            y_pred = model.predict(fh=fh)

        mase_metric = MeanAbsoluteScaledError()
        smape_metric = MeanAbsolutePercentageError(symmetric=True)

        mase = _safe_float(mase_metric(y_test, y_pred, y_train=y_train))
        smape = _safe_float(smape_metric(y_test, y_pred))
        mae = _safe_float(np.mean(np.abs(y_test.values - y_pred.values)))

        return {
            "name": name,
            "mase": mase,
            "smape_pct": None if smape is None else round(smape * 100.0, 4),
            "mae": mae,
            "error": None,
            "correction_hint": None,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
        }

    except MemoryError:
        return {
            "name": name,
            "mase": None,
            "smape_pct": None,
            "mae": None,
            "error": "MemoryError",
            "correction_hint": "Model exceeded available RAM. Hardware constraint hit.",
        }
    except TimeoutError:
        return {
            "name": name,
            "mase": None,
            "smape_pct": None,
            "mae": None,
            "error": "TimeoutError",
            "correction_hint": "Model exceeded time limit.",
        }
    except concurrent.futures.TimeoutError:
        return {
            "name": name,
            "mase": None,
            "smape_pct": None,
            "mae": None,
            "error": "TimeoutError",
            "correction_hint": "Model exceeded time limit.",
        }
    except Exception as e:
        return {
            "name": name,
            "mase": None,
            "smape_pct": None,
            "mae": None,
            "error": str(e)[:100],
            "correction_hint": None,
        }


def evaluate_parallel(candidates: List[str], y: pd.Series, horizon: int) -> List[Dict[str, Any]]:
    """Evaluate candidates in parallel and return successful results sorted by MASE."""
    global LAST_ERRORS
    try:
        LAST_ERRORS = []
        if not candidates:
            return []

        successful: List[Dict[str, Any]] = []
        max_workers = min(len(candidates), 4)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_name = {
                executor.submit(evaluate_single, name, y, horizon): name for name in candidates
            }

            for future, name in future_to_name.items():
                try:
                    result = future.result(timeout=120)
                except concurrent.futures.TimeoutError:
                    result = {
                        "name": name,
                        "mase": None,
                        "smape_pct": None,
                        "mae": None,
                        "error": "TimeoutError",
                        "correction_hint": "Model exceeded time limit.",
                    }
                except Exception as e:
                    result = {
                        "name": name,
                        "mase": None,
                        "smape_pct": None,
                        "mae": None,
                        "error": str(e)[:100],
                        "correction_hint": None,
                    }

                if result.get("error") is None and result.get("mase") is not None:
                    successful.append(result)
                else:
                    LAST_ERRORS.append(result)

        successful.sort(key=lambda r: float(r.get("mase", float("inf"))))
        return successful

    except Exception as e:
        LAST_ERRORS = [
            {
                "name": "parallel_executor",
                "mase": None,
                "smape_pct": None,
                "mae": None,
                "error": str(e)[:100],
                "correction_hint": "Parallel evaluation failed. Falling back to safe defaults.",
            }
        ]
        return []


def get_evaluation_errors() -> List[Dict[str, Any]]:
    """Return errored model evaluations captured during parallel run."""
    try:
        return list(LAST_ERRORS)
    except Exception:
        return []

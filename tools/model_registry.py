"""Tier-based model candidate registry for ARRO."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import requests

# Torch is optional; availability controls deep-learning-only additions.
try:
    import torch  # type: ignore

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


SKIPPED_WITHOUT_GPU = ["NHiTSModel", "TFTModel", "PatchTSTForecaster", "TimesNetModel"]


def _build_registry() -> Dict[Tuple[str, str], List[str]]:
    """Build a static tier+seasonality index once at import time."""
    registry: Dict[Tuple[str, str], List[str]] = {
        ("lightweight", "seasonal"): ["AutoARIMA", "ExponentialSmoothing", "ThetaForecaster"],
        ("lightweight", "non_seasonal"): ["AutoARIMA", "NaiveForecaster", "ThetaForecaster"],
        ("ml", "seasonal"): ["AutoARIMA", "ExponentialSmoothing", "DirectTabularRegressionForecaster"],
        ("ml", "non_seasonal"): ["AutoARIMA", "DirectTabularRegressionForecaster", "ThetaForecaster"],
        ("deep_learning", "seasonal"): [
            "AutoARIMA",
            "ExponentialSmoothing",
            "DirectTabularRegressionForecaster",
        ],
        ("deep_learning", "non_seasonal"): [
            "AutoARIMA",
            "DirectTabularRegressionForecaster",
            "ThetaForecaster",
        ],
    }

    # Deep-learning enrichments are always proposed; evaluator will safely skip unsupported models.
    registry[("deep_learning", "seasonal")].extend(["NHiTSModel", "TFTModel"])
    registry[("deep_learning", "non_seasonal")].extend(["NHiTSModel", "TFTModel"])

    return registry


MODEL_INDEX = _build_registry()
_MCP_CACHE: Dict[str, object] = {"estimators": None, "ts": 0.0, "source": "static"}


def _normalize_estimator_names(payload: object) -> List[str]:
    """Normalize common MCP estimator payload formats into a name list."""
    names: List[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("name"), str):
                    names.append(item["name"])
                elif isinstance(item.get("estimator"), str):
                    names.append(item["estimator"])
    elif isinstance(payload, dict):
        for key in ["estimators", "data", "result", "items"]:
            if key in payload:
                return _normalize_estimator_names(payload[key])
    return names


def _get_estimators_from_mcp() -> List[str]:
    """Try to fetch estimator names from a running sktime-mcp server."""
    now = time.time()
    if isinstance(_MCP_CACHE.get("estimators"), list) and (now - float(_MCP_CACHE.get("ts", 0.0)) < 60):
        return list(_MCP_CACHE["estimators"])

    base_url = os.getenv("SKTIME_MCP_URL", "http://127.0.0.1:8000").rstrip("/")
    candidate_paths = [
        "/list_estimators",
        "/estimators",
        "/tools/list_estimators",
        "/api/list_estimators",
    ]

    for path in candidate_paths:
        try:
            response = requests.get(f"{base_url}{path}", timeout=2)
            if response.status_code != 200:
                continue
            data = response.json()
            names = _normalize_estimator_names(data)
            if names:
                _MCP_CACHE["estimators"] = names
                _MCP_CACHE["ts"] = now
                _MCP_CACHE["source"] = "sktime-mcp"
                return names
        except Exception:
            continue

    _MCP_CACHE["source"] = "static"
    return []


def get_candidates(tier: str, is_seasonal: bool) -> List[str]:
    """Return candidate model names for a given tier and seasonality flag."""
    try:
        mcp_estimators = set(_get_estimators_from_mcp())
        season_key = "seasonal" if is_seasonal else "non_seasonal"
        key = (tier, season_key)
        preferred = list(MODEL_INDEX.get(key, MODEL_INDEX[("lightweight", "non_seasonal")]))
        if not mcp_estimators:
            return preferred

        filtered = [name for name in preferred if name in mcp_estimators]
        return filtered if filtered else preferred
    except Exception:
        return ["AutoARIMA", "NaiveForecaster", "ThetaForecaster"]


def get_skipped(tier: str) -> List[str]:
    """Return models skipped due to current hardware constraints."""
    try:
        if tier == "deep_learning":
            return []
        return list(SKIPPED_WITHOUT_GPU)
    except Exception:
        return list(SKIPPED_WITHOUT_GPU)


def get_tier_description(tier: str) -> str:
    """Return a human-readable description of tier capabilities."""
    try:
        descriptions = {
            "lightweight": "CPU-first constrained tier for fast statistical baselines.",
            "ml": "Balanced CPU+RAM tier supporting richer tabular forecasting pipelines.",
            "deep_learning": "GPU-optimized tier with optional neural forecasting candidates.",
        }
        return descriptions.get(tier, "Unknown tier; fallback baseline strategy will be used.")
    except Exception:
        return "Unknown tier; fallback baseline strategy will be used."


def get_registry_source() -> str:
    """Return candidate registry source for diagnostics/display."""
    try:
        return str(_MCP_CACHE.get("source", "static"))
    except Exception:
        return "static"

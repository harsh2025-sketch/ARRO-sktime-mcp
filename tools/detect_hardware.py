"""Hardware detection with cache-backed tiering for ARRO."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict

import psutil
from platformdirs import user_cache_dir

MOCK_GPU = False


CACHE_DIR = Path(user_cache_dir("arro"))
CACHE_FILE = CACHE_DIR / "hardware_cache.json"


def _assign_tier(gpu_available: bool, ram_gb: float, cpu_cores: int) -> str:
    """Assign compute tier based on available resources."""
    if gpu_available:
        return "deep_learning"
    if ram_gb >= 8 and cpu_cores >= 4:
        return "ml"
    return "lightweight"


def _build_tier_lists(tier: str) -> tuple[list[str], list[str], str | None]:
    """Build available and unavailable tier lists with reason."""
    all_tiers = ["lightweight", "ml", "deep_learning"]
    tier_rank = {"lightweight": 0, "ml": 1, "deep_learning": 2}
    rank = tier_rank[tier]

    available = [t for t in all_tiers if tier_rank[t] <= rank]
    unavailable = [t for t in all_tiers if t not in available]

    unavailable_reason = None
    if unavailable:
        unavailable_reason = "Insufficient hardware resources for higher tiers."

    return available, unavailable, unavailable_reason


def _detect_live() -> Dict[str, Any]:
    """Perform live hardware detection without cache usage."""
    cpu_cores = psutil.cpu_count(logical=False) or 1
    cpu_threads = psutil.cpu_count(logical=True) or cpu_cores
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)

    gpu_available = False
    gpu_name = None
    gpu_vram_gb = None

    # Torch is optional and imported lazily.
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
            gpu_props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(float(gpu_props.total_memory) / (1024**3), 2)
    except Exception:
        gpu_available = False
        gpu_name = None
        gpu_vram_gb = None

    tier = _assign_tier(gpu_available, ram_gb, cpu_cores)

    if gpu_available:
        reason = "GPU detected. Deep learning tier unlocked."
    elif tier == "ml":
        reason = "Sufficient CPU and RAM detected for traditional ML forecasting."
    else:
        reason = "Resource-constrained setup. Lightweight forecasting models recommended."

    # Demo override for recordings and deterministic examples.
    if MOCK_GPU:
        gpu_available = True
        gpu_name = "NVIDIA RTX 4060 (Demo Mock)"
        gpu_vram_gb = 8.0
        tier = "deep_learning"
        reason = "MOCK_GPU enabled. Simulated GPU tier for demo mode."

    available_tiers, unavailable_tiers, unavailable_reason = _build_tier_lists(tier)

    return {
        "os": platform.platform(),
        "cpu_cores": int(cpu_cores),
        "cpu_threads": int(cpu_threads),
        "ram_gb": float(ram_gb),
        "gpu_available": bool(gpu_available),
        "gpu_name": gpu_name,
        "gpu_vram_gb": float(gpu_vram_gb) if gpu_vram_gb is not None else None,
        "recommended_tier": tier,
        "reason": reason,
        "available_tiers": available_tiers,
        "unavailable_tiers": unavailable_tiers,
        "unavailable_reason": unavailable_reason,
    }


def detect_hardware_tool() -> Dict[str, Any]:
    """Detect hardware and return a cache-aware result dict."""
    start = time.perf_counter()
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        if CACHE_FILE.exists():
            with CACHE_FILE.open("r", encoding="utf-8") as f:
                cached_data = json.load(f)

            # Honor dynamic demo mode by overriding cached values when needed.
            if MOCK_GPU and cached_data.get("recommended_tier") != "deep_learning":
                cached_data["gpu_available"] = True
                cached_data["gpu_name"] = "NVIDIA RTX 4060 (Demo Mock)"
                cached_data["gpu_vram_gb"] = 8.0
                cached_data["recommended_tier"] = "deep_learning"
                cached_data["reason"] = "MOCK_GPU enabled. Simulated GPU tier for demo mode."
                available, unavailable, unavail_reason = _build_tier_lists("deep_learning")
                cached_data["available_tiers"] = available
                cached_data["unavailable_tiers"] = unavailable
                cached_data["unavailable_reason"] = unavail_reason

            cached_data["cached"] = True
            cached_data["detection_ms"] = round((time.perf_counter() - start) * 1000.0, 3)
            return cached_data

        data = _detect_live()
        data["cached"] = False
        data["detection_ms"] = round((time.perf_counter() - start) * 1000.0, 3)

        with CACHE_FILE.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return data

    except Exception as e:
        # Never crash the agent; return structured fallback.
        detection_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return {
            "os": platform.platform(),
            "cpu_cores": 1,
            "cpu_threads": 1,
            "ram_gb": 0.0,
            "gpu_available": False,
            "gpu_name": None,
            "gpu_vram_gb": None,
            "recommended_tier": "lightweight",
            "reason": f"Hardware detection failed: {str(e)[:120]}",
            "available_tiers": ["lightweight"],
            "unavailable_tiers": ["ml", "deep_learning"],
            "unavailable_reason": "Detection error fallback.",
            "cached": False,
            "detection_ms": detection_ms,
        }


def clear_hardware_cache() -> Dict[str, Any]:
    """Clear local hardware cache file."""
    try:
        if CACHE_FILE.exists():
            os.remove(CACHE_FILE)
        return {"ok": True, "cache_file": str(CACHE_FILE)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120], "cache_file": str(CACHE_FILE)}

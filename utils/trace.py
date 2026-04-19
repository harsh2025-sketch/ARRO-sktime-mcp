"""Thread-safe reasoning trace storage for ARRO."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, List


class ReasoningTrace:
    """Stores all agent decisions and outputs in a thread-safe structure."""

    def __init__(self) -> None:
        """Initialize empty trace containers."""
        self._lock = Lock()
        self._steps: List[Dict[str, Any]] = []
        self._winner: Dict[str, Any] = {}
        self._code: str = ""
        self._hardware_note: str = ""

    def _timestamp(self) -> str:
        """Return an ISO 8601 UTC timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def log_step(self, step_name: str, data: Dict[str, Any]) -> None:
        """Append a general step entry."""
        with self._lock:
            self._steps.append(
                {
                    "type": "step",
                    "step_name": step_name,
                    "data": data,
                    "timestamp": self._timestamp(),
                }
            )

    def log_llm_thought(self, thought: str) -> None:
        """Append an LLM reasoning thought."""
        with self._lock:
            self._steps.append(
                {
                    "type": "llm_thought",
                    "thought": thought,
                    "timestamp": self._timestamp(),
                }
            )

    def log_tool_call(self, tool_name: str, result: Dict[str, Any]) -> None:
        """Append a tool call log with result payload."""
        with self._lock:
            self._steps.append(
                {
                    "type": "tool_call",
                    "tool_name": tool_name,
                    "result": result,
                    "timestamp": self._timestamp(),
                }
            )

    def log_correction(self, hint: str, round: int) -> None:
        """Append refinement loop correction information."""
        with self._lock:
            self._steps.append(
                {
                    "type": "correction",
                    "hint": hint,
                    "round": round,
                    "timestamp": self._timestamp(),
                }
            )

    def set_winner(self, model_name: str, mase: float, smape: float) -> None:
        """Store final winner metadata."""
        with self._lock:
            self._winner = {
                "model_name": model_name,
                "mase": mase,
                "smape_pct": smape,
                "timestamp": self._timestamp(),
            }

    def set_code(self, code: str) -> None:
        """Store generated reproducible code snippet."""
        with self._lock:
            self._code = code

    def set_hardware_note(self, note: str) -> None:
        """Store final hardware note shown in outputs."""
        with self._lock:
            self._hardware_note = note

    def get_full_trace(self) -> Dict[str, Any]:
        """Return full trace snapshot."""
        with self._lock:
            return {
                "steps": list(self._steps),
                "winner": dict(self._winner),
                "sktime_code": self._code,
                "hardware_note": self._hardware_note,
                "step_count": len(self._steps),
            }

    def get_steps(self) -> List[Dict[str, Any]]:
        """Return just the chronological steps list."""
        with self._lock:
            return list(self._steps)

"""Conversational ARRO agent for terminal and Streamlit chat."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import tools.detect_hardware as detect_hardware
from agent.loop import run_arro
from agent.ollama_client import call_ollama


console = Console()


@dataclass
class ChatResponse:
    """Terminal-friendly chat response."""

    text: str
    result: Optional[Dict[str, Any]] = None
    kind: str = "general"


def _fmt_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def _fmt_int(value: Any) -> str:
    try:
        return str(int(value))
    except Exception:
        return "-"


def _normalize_dataset_name(text: str) -> str:
    lowered = text.lower()
    if "retail" in lowered or "sales" in lowered:
        return "retail_sales"
    if "airline" in lowered:
        return "airline"
    return "airline"


def _normalize_horizon(text: str, default: int = 12) -> int:
    match = re.search(r"(\d+)\s*(?:month|months|step|steps|period|periods)", text.lower())
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\b(\d+)\b", text)
    if numbers:
        return int(numbers[0])
    return default


class ChatAgent:
    """Stateful conversational wrapper around ARRO."""

    def __init__(self) -> None:
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_dataset: Optional[str] = None
        self.last_horizon: Optional[int] = None

    def parse_intent(self, user_message: str) -> Dict[str, Any]:
        prompt = f"""
Extract these fields from the user message.
Return ONLY a JSON object, nothing else.

Message: {user_message}

Fields to extract:
- intent: one of [forecast, gpu_simulation, explain_skip, show_code, ask_winner, change_dataset, change_horizon, general]
- dataset: "airline" or "retail_sales" or null
- horizon: integer or null
- mock_gpu: true if user mentions GPU/upgrade/better hardware

Example outputs:
{{"intent": "forecast", "dataset": "retail_sales", "horizon": 6, "mock_gpu": false}}
{{"intent": "gpu_simulation", "dataset": null, "horizon": null, "mock_gpu": true}}
{{"intent": "show_code", "dataset": null, "horizon": null, "mock_gpu": false}}
"""

        try:
            raw = call_ollama(prompt, model="llama3")
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            candidate = match.group(0) if match else raw
            data = json.loads(candidate)
        except Exception:
            data = {}

        message = user_message.lower()
        dataset = data.get("dataset")
        if not dataset:
            dataset = _normalize_dataset_name(message)

        horizon = data.get("horizon")
        if horizon is None:
            horizon = _normalize_horizon(message, self.last_horizon or 12)

        mock_gpu = bool(data.get("mock_gpu", False)) or any(
            token in message for token in ["gpu", "better hardware", "upgrade", "simulate gpu", "what if i had a gpu"]
        )

        intent = str(data.get("intent", "")).strip().lower()
        if not intent:
            if "code" in message:
                intent = "show_code"
            elif "winner" in message:
                intent = "ask_winner"
            elif "why" in message or "skip" in message:
                intent = "explain_skip"
            elif mock_gpu and ("what if" in message or "gpu" in message):
                intent = "gpu_simulation"
            else:
                intent = "forecast"

        if intent not in {
            "forecast",
            "gpu_simulation",
            "explain_skip",
            "show_code",
            "ask_winner",
            "change_dataset",
            "change_horizon",
            "general",
        }:
            intent = "general"

        return {
            "intent": intent,
            "dataset": dataset,
            "horizon": int(horizon) if horizon else 12,
            "mock_gpu": mock_gpu,
        }

    def _run_forecast(self, dataset: str, horizon: int, mock_gpu: bool, goal: str) -> Dict[str, Any]:
        detect_hardware.MOCK_GPU = bool(mock_gpu)
        os.environ["ARRO_MOCK_GPU"] = "1" if mock_gpu else "0"
        result = run_arro(dataset_name=dataset, horizon=horizon, user_goal=goal, verbose=False)
        self.last_result = result
        self.last_dataset = dataset
        self.last_horizon = horizon
        return result

    def _results_table(self, result: Dict[str, Any]) -> Optional[pd.DataFrame]:
        rows = []
        winner = result.get("winner")
        for item in result.get("all_results", []):
            rows.append(
                {
                    "model": item.get("name"),
                    "mase": item.get("mase"),
                    "smape_pct": item.get("smape_pct"),
                    "mae": item.get("mae"),
                    "winner": item.get("name") == winner,
                }
            )
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["mase_sort"] = pd.to_numeric(df["mase"], errors="coerce").fillna(float("inf"))
        df = df.sort_values(["winner", "mase_sort"], ascending=[False, True]).drop(columns=["mase_sort"])
        return df.reset_index(drop=True)

    def _forecast_chart(self, result: Dict[str, Any]) -> Optional[go.Figure]:
        y_train = result.get("y_train")
        y_test = result.get("y_test")
        y_pred = result.get("y_pred")
        if y_train is None or y_pred is None:
            return None

        history = pd.concat([y_train, y_test]) if y_test is not None else y_train
        hist_x = [str(x) for x in history.index]
        pred_x = [str(x) for x in y_pred.index]
        pred_x_rev = list(reversed(pred_x))

        residuals = None
        if y_test is not None:
            residuals = pd.Series(y_test.values) - pd.Series(y_pred.values[: len(y_test)])
        sigma = float(residuals.std(ddof=1)) if residuals is not None and len(residuals) > 1 else 0.0

        lower80 = y_pred.values - 1.28 * sigma
        upper80 = y_pred.values + 1.28 * sigma
        lower95 = y_pred.values - 1.96 * sigma
        upper95 = y_pred.values + 1.96 * sigma

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_x,
                y=history.values,
                mode="lines",
                name="Historical",
                line=dict(color="#1f77b4", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pred_x + pred_x_rev,
                y=list(upper95) + list(lower95[::-1]),
                fill="toself",
                fillcolor="rgba(255,165,0,0.12)",
                line=dict(color="rgba(255,165,0,0)"),
                hoverinfo="skip",
                name="95% PI",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pred_x + pred_x_rev,
                y=list(upper80) + list(lower80[::-1]),
                fill="toself",
                fillcolor="rgba(255,165,0,0.22)",
                line=dict(color="rgba(255,165,0,0)"),
                hoverinfo="skip",
                name="80% PI",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pred_x,
                y=y_pred.values,
                mode="lines",
                name="Forecast",
                line=dict(color="#ff8c00", width=3, dash="dash"),
            )
        )
        fig.update_layout(title="Forecast vs Historical", xaxis_title="Time", yaxis_title="Value", template="plotly_white")
        return fig

    def _forecast_markdown(self, result: Dict[str, Any]) -> str:
        hardware = result.get("hardware", {})
        metadata = result.get("metadata", {})
        seasonality = result.get("seasonality", {})
        structural_break = result.get("structural_break", {})
        candidates = result.get("candidates", [])
        skipped = result.get("skipped", [])
        all_results = result.get("all_results", [])
        verification = result.get("verification", {})

        rows = []
        for item in sorted(all_results, key=lambda row: float(row.get("mase")) if row.get("mase") is not None else float("inf")):
            marker = " ★" if item.get("name") == result.get("winner") else ""
            rows.append(
                f"| {item.get('name')}{marker} | {_fmt_float(item.get('mase'), 4)} | {_fmt_float(item.get('smape_pct'))} |"
            )

        lines = [
            "### ⚙️ Hardware Check",
            f"**Your system:** {_fmt_int(hardware.get('cpu_cores'))}-core CPU, {hardware.get('ram_gb', '-')}GB RAM, GPU: {hardware.get('gpu_name') or 'None'}",
            f"**Tier assigned:** {(hardware.get('recommended_tier') or '-').upper()}",
            f"**Reason:** {hardware.get('reason', 'No reason available.')}",
            "",
            "### 📊 Data Profile",
            f"**Length:** {metadata.get('length', '-')} observations",
            f"**Trend:** {metadata.get('trend', 'unknown')}",
            f"**Seasonality:** {'YES — period ' + str(seasonality.get('period')) if seasonality.get('is_seasonal') else 'None'}",
            f"**Structural breaks:** {'None found' if not structural_break.get('break_detected') else 'Detected at position ' + str(structural_break.get('location'))}",
            "",
            "### 🧠 Model Selection",
            f"**Testing:** {', '.join(candidates) if candidates else 'None'}",
            f"**Skipped (GPU needed):** {', '.join(skipped) if skipped else 'None'}",
            f"*{result.get('planning_thought', 'ARRO selected models based on the detected hardware and data profile.')}*",
            "",
            "### ⚡ Results",
        ]

        if rows:
            lines.append("| Model | MASE | sMAPE % |")
            lines.append("|-------|------|---------|")
            lines.extend(rows)

        lines.extend(
            [
                "",
                f"### 🏆 Winner: {result.get('winner')}",
                f"**Accuracy:** {_fmt_float(result.get('smape_pct'))}% average error",
                f"**Quality:** {verification.get('verdict', 'UNKNOWN')}",
                result.get("reflection_thought", "ARRO selected the strongest model for this hardware and data profile."),
                f"> {result.get('hardware_note', 'No hardware note available.')}",
            ]
        )

        return "\n".join(lines)

    def _gpu_comparison_text(self, cpu_result: Dict[str, Any], gpu_result: Dict[str, Any]) -> str:
        cpu_models = cpu_result.get("candidates", [])
        gpu_models = gpu_result.get("candidates", [])
        cpu_skipped = set(cpu_result.get("skipped", []))
        gpu_skipped = set(gpu_result.get("skipped", []))

        def _mark(models: list[str], skipped: set[str]) -> list[str]:
            marked = []
            for model in models:
                label = model if model not in skipped else f"{model} (skipped)"
                marked.append(label)
            return marked

        left_models = _mark(cpu_models, cpu_skipped)
        right_models = _mark(gpu_models, gpu_skipped)

        lines = [
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "🔄  GPU Simulation — What Changes",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "",
            "YOUR LAPTOP (CPU)        GPU MACHINE",
            "───────────────────────────────────────",
            f"Tier: {str(cpu_result.get('tier', 'lightweight')).upper():<20} Tier: {str(gpu_result.get('tier', 'deep_learning')).upper()}",
        ]

        for model in sorted(set(left_models + right_models)):
            left = "✓ " + model.replace(" (skipped)", "") if model.replace(" (skipped)", "") in cpu_models and model.replace(" (skipped)", "") not in cpu_skipped else f"✗ {model.replace(' (skipped)', '')} (no GPU)"
            right = "✓ " + model.replace(" (skipped)", "") if model.replace(" (skipped)", "") in gpu_models else f"✗ {model.replace(' (skipped)', '')}"
            lines.append(f"{left:<28} {right}")

        lines.extend(
            [
                "",
                f"Winner (CPU): {cpu_result.get('winner')}  MASE={_fmt_float(cpu_result.get('mase'), 4)}",
                f"Winner (GPU): {gpu_result.get('winner')}  MASE={_fmt_float(gpu_result.get('mase'), 4)}",
                "",
                "Same data. Different hardware. Different best model.",
                "This is why hardware-aware forecasting matters.",
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            ]
        )

        return "\n".join(lines)

    def print_forecast_response(self, result: Dict[str, Any]) -> None:
        console.print(Panel(self._forecast_markdown(result), border_style="cyan", title="ARRO Result"))

    def print_gpu_comparison(self, cpu_result: Dict[str, Any], gpu_result: Dict[str, Any]) -> None:
        console.print(Panel(self._gpu_comparison_text(cpu_result, gpu_result), border_style="magenta", title="GPU Comparison"))

    def handle_message(self, user_message: str) -> ChatResponse:
        intent = self.parse_intent(user_message)
        return self._dispatch(user_message, intent, for_ui=False)

    def handle_message_for_ui(self, user_message: str) -> Dict[str, Any]:
        intent = self.parse_intent(user_message)
        response = self._dispatch(user_message, intent, for_ui=True)
        chart = None
        table = None
        code = None
        if response.result and response.kind in {"forecast", "gpu_simulation"}:
            chart = self._forecast_chart(response.result)
            table = self._results_table(response.result)
            code = response.result.get("sktime_code")
        elif response.result and response.kind == "show_code":
            code = response.result.get("sktime_code")
        elif response.kind == "ask_winner" and self.last_result:
            code = self.last_result.get("sktime_code")
        return {
            "text": response.text,
            "chart": chart,
            "table": table,
            "code": code,
        }

    def _dispatch(self, user_message: str, intent: Dict[str, Any], for_ui: bool) -> ChatResponse:
        intent_name = intent.get("intent", "general")
        dataset = intent.get("dataset") or self.last_dataset or "airline"
        horizon = int(intent.get("horizon") or self.last_horizon or 12)
        mock_gpu = bool(intent.get("mock_gpu", False))

        if intent_name == "gpu_simulation":
            base_dataset = self.last_dataset or dataset
            base_horizon = self.last_horizon or horizon
            cpu_result = self._run_forecast(base_dataset, base_horizon, False, user_message)
            gpu_result = self._run_forecast(base_dataset, base_horizon, True, user_message)
            return ChatResponse(text=self._gpu_comparison_text(cpu_result, gpu_result), result=gpu_result, kind="gpu_simulation")

        if intent_name == "show_code":
            if not self.last_result:
                return ChatResponse(text="Run a forecast first, then I can show the code.", kind="show_code")
            code = self.last_result.get("sktime_code", "# Code unavailable")
            return ChatResponse(text=code, result=self.last_result, kind="show_code")

        if intent_name == "ask_winner":
            if not self.last_result:
                return ChatResponse(text="Run a forecast first so I can tell you the winner.", kind="ask_winner")
            text = (
                f"{self.last_result.get('winner')} won with MASE={_fmt_float(self.last_result.get('mase'), 4)} "
                f"and sMAPE={_fmt_float(self.last_result.get('smape_pct'))}%"
            )
            return ChatResponse(text=text, result=self.last_result, kind="ask_winner")

        if intent_name == "explain_skip":
            if not self.last_result:
                return ChatResponse(text="Run a forecast first so I can explain model selection.", kind="explain_skip")
            hardware = self.last_result.get("hardware", {})
            skipped = self.last_result.get("skipped", [])
            text = (
                "NHiTS and similar deep learning models were skipped because the current hardware tier is "
                f"{hardware.get('recommended_tier', 'lightweight')}, GPU is {hardware.get('gpu_name') or 'not detected'}, "
                f"and ARRO keeps the model set aligned with the machine's resources. Skipped models: {', '.join(skipped) if skipped else 'none'}."
            )
            return ChatResponse(text=text, result=self.last_result, kind="explain_skip")

        if intent_name == "general":
            answer = call_ollama(
                f"User question: {user_message}\nAnswer as ARRO in one or two concise sentences.",
                model="llama3",
            )
            return ChatResponse(text=answer, result=self.last_result, kind="general")

        result = self._run_forecast(dataset, horizon, mock_gpu, user_message)
        text = self._forecast_markdown(result)
        return ChatResponse(text=text, result=result, kind="forecast")


ARROChatAgent = ChatAgent

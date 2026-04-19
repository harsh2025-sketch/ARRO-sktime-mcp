"""Streamlit UI entry point for ARRO."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import tools.detect_hardware as detect_hardware
from agent.loop import run_arro

st.set_page_config(page_title="ARRO - Agentic Forecaster", page_icon="ARRO", layout="wide")

if "arro_result" not in st.session_state:
    st.session_state.arro_result = None
if "arro_ran" not in st.session_state:
    st.session_state.arro_ran = False


def _extract_step_view(trace_steps: List[Dict[str, Any]], result: Dict[str, Any] | None) -> Dict[str, Dict[str, Any]]:
    """Map trace entries into fixed UI steps."""
    view = {
        "step1": {"title": "⚙️ Step 1: Environment Audit", "tools": [], "thought": None},
        "step2": {"title": "📊 Step 2: Data Intelligence", "tools": [], "thought": None},
        "step3": {"title": "🧠 Step 3: Hardware-Constrained Planning", "tools": [], "thought": None},
        "step4": {"title": "⚡ Step 4: Parallel Evaluation", "tools": [], "thought": None},
        "step5": {"title": "✅ Step 5: Statistical Verification", "tools": [], "thought": None},
        "step6": {"title": "🏆 Step 6: Final Result", "tools": [], "thought": None},
    }

    for item in trace_steps:
        item_type = item.get("type")
        tool_name = item.get("tool_name", "")
        if item_type == "tool_call":
            if tool_name == "detect_hardware_tool":
                view["step1"]["tools"].append(item)
            elif tool_name in {"load_dataset", "extract_metadata", "detect_seasonality", "check_structural_break"}:
                view["step2"]["tools"].append(item)
            elif tool_name in {"get_candidates", "get_skipped"}:
                view["step3"]["tools"].append(item)
            elif tool_name == "evaluate_parallel" or str(tool_name).startswith("evaluation_error"):
                view["step4"]["tools"].append(item)
            elif tool_name == "verify_forecast_quality":
                view["step5"]["tools"].append(item)
            else:
                view["step6"]["tools"].append(item)
        elif item_type == "llm_thought":
            thought = item.get("thought")
            if view["step3"]["thought"] is None:
                view["step3"]["thought"] = thought
            else:
                view["step6"]["thought"] = thought
        elif item_type == "step" and item.get("step_name") == "final_result":
            view["step6"]["tools"].append(item)

    if result and result.get("winner") and not view["step6"]["tools"]:
        view["step6"]["tools"].append(
            {
                "type": "result",
                "tool_name": "final_result",
                "result": {
                    "winner": result.get("winner"),
                    "mase": result.get("mase"),
                    "smape_pct": result.get("smape_pct"),
                    "verification": (result.get("verification") or {}).get("verdict"),
                },
            }
        )

    return view


def _render_reasoning(trace_steps: List[Dict[str, Any]], result: Dict[str, Any] | None) -> None:
    """Render reasoning log exactly once."""
    st.subheader("Agent Reasoning")
    step_view = _extract_step_view(trace_steps, result)

    for key in ["step1", "step2", "step3", "step4", "step5", "step6"]:
        section = step_view[key]
        with st.expander(section["title"], expanded=(key in {"step1", "step2", "step3"})):
            if section["tools"]:
                for tool in section["tools"]:
                    st.markdown(f"**Tool:** {tool.get('tool_name', tool.get('step_name', 'event'))}")
                    if tool.get("result") is not None:
                        st.json(tool.get("result"))
                    elif tool.get("data") is not None:
                        st.json(tool.get("data"))
                    else:
                        st.json(tool)
            else:
                st.caption("Waiting for this step...")

            if section["thought"] and key in {"step3", "step6"}:
                st.markdown("**LLM Thought**")
                st.write(section["thought"])


def _build_forecast_figure(result: Dict[str, Any]) -> go.Figure:
    """Build forecast chart with 80/95 prediction intervals."""
    fig = go.Figure()
    y_train = result.get("y_train")
    y_test = result.get("y_test")
    y_pred = result.get("y_pred")

    if y_train is None or y_test is None or y_pred is None:
        return fig

    history = pd.concat([y_train, y_test])
    residuals = np.asarray(y_test.values) - np.asarray(y_pred.values)
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0

    # Plotly cannot JSON-serialize pandas Period objects, so normalize x-axis to strings.
    history_x = [str(x) for x in history.index]
    pred_x = [str(x) for x in y_pred.index]
    pred_x_rev = list(reversed(pred_x))

    lower80 = y_pred.values - 1.28 * sigma
    upper80 = y_pred.values + 1.28 * sigma
    lower95 = y_pred.values - 1.96 * sigma
    upper95 = y_pred.values + 1.96 * sigma

    fig.add_trace(
        go.Scatter(
            x=history_x,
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

    fig.update_layout(
        title="Forecast vs Historical",
        xaxis_title="Time",
        yaxis_title="Value",
        template="plotly_white",
    )
    return fig


def _render_results_table(result: Dict[str, Any]) -> None:
    """Render candidate result table with winner highlight."""
    rows = []
    winner = result.get("winner")
    for r in result.get("all_results", []):
        rows.append(
            {
                "name": r.get("name"),
                "mase": r.get("mase"),
                "smape_pct": r.get("smape_pct"),
                "mae": r.get("mae"),
                "error": r.get("error"),
                "winner": r.get("name") == winner,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No evaluation results available.")
        return

    def _highlight(row: pd.Series) -> List[str]:
        if bool(row.get("winner")):
            return ["background-color: rgba(0, 200, 0, 0.2)"] * len(row)
        return [""] * len(row)

    st.dataframe(df.style.apply(_highlight, axis=1), width="stretch")


def main() -> None:
    """Run ARRO Streamlit UI."""
    st.title("ARRO - Agentic Resource & Runtime Orchestrator")
    st.caption("Hardware-aware, statistically verified agentic forecasting")

    st.sidebar.title("ARRO Configuration")
    dataset = st.sidebar.selectbox("Dataset", ["airline"])
    horizon = st.sidebar.slider("Forecast Horizon", 6, 24, 12)
    goal = st.sidebar.text_input("Goal", "Forecast the next period")
    mock_gpu = st.sidebar.checkbox("Mock GPU (Demo Mode)")
    run_button = st.sidebar.button("▶ Run ARRO Agent", type="primary")

    if run_button:
        st.session_state.arro_ran = False
        st.session_state.arro_result = None
        detect_hardware.MOCK_GPU = bool(mock_gpu)

        with st.spinner("ARRO is running..."):
            result = run_arro(
                dataset_name=dataset,
                horizon=int(horizon),
                user_goal=goal,
                verbose=False,
            )
            st.session_state.arro_result = result
            st.session_state.arro_ran = True

    if not st.session_state.arro_ran:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info("Run the agent to see hardware info")
        with col2:
            st.info("Run the agent to see data profile")
        with col3:
            st.info("Run the agent to see results")
        return

    result = st.session_state.arro_result
    if not result:
        st.error("Run completed but no result was returned.")
        return

    hw = result.get("hardware", {})
    meta = result.get("metadata", {})
    season = result.get("seasonality", {})

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Hardware")
        st.metric("CPU Cores", hw.get("cpu_cores", "-"))
        st.metric("RAM", f"{hw.get('ram_gb', '-')} GB")
        st.metric("GPU", hw.get("gpu_name") or "None")
        st.metric("Tier", str(hw.get("recommended_tier", "-")).upper())

    with col2:
        st.subheader("Data Profile")
        st.metric("Length", meta.get("length", "-"))
        st.metric("Trend", meta.get("trend", "-"))
        st.metric("Seasonal", "YES" if season.get("is_seasonal") else "NO")
        if season.get("is_seasonal"):
            st.metric("Period", season.get("period", "-"))

    with col3:
        st.subheader("Result")
        st.metric("Winner", result.get("winner", "-"))
        st.metric("MASE", result.get("mase", "-"))
        st.metric("sMAPE", f"{result.get('smape_pct', '-')}%")
        verdict = (result.get("verification") or {}).get("verdict")
        if verdict == "PASS":
            st.success("Verified: PASS")
        else:
            st.warning("Verified: FAIL (best available)")

    trace_steps = (result.get("trace") or {}).get("steps", [])
    _render_reasoning(trace_steps, result)

    left, right = st.columns(2)
    with left:
        st.subheader("Forecast")
        fig = _build_forecast_figure(result)
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Results Table")
        _render_results_table(result)

    info_left, info_right = st.columns(2)
    with info_left:
        st.info(result.get("hardware_note", "No hardware note available."))
    with info_right:
        st.code(result.get("sktime_code", "# Code unavailable"), language="python")

    with st.expander("Full Reasoning Trace (JSON)"):
        st.json(result.get("trace", {}))


if __name__ == "__main__":
    main()

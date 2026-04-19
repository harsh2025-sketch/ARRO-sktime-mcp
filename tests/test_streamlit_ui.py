"""Test ARRO Streamlit UI with Dataset Upload and Chat

This test demonstrates ARRO's Streamlit web interface, including:
- Dashboard tab with single-run forecasting
- Chat tab with conversational interface
- Dataset upload capability
- Hardware-aware model selection
- GPU simulation mode

Usage:
    streamlit run tests/test_streamlit_ui.py

Features Tested:
    1. Dashboard: Configure dataset, horizon, goal → Run → View results
    2. Chat: Interactive conversation about forecasts
    3. Upload: CSV upload with auto-validation
    4. Hardware Info: Display system capabilities
    5. Model Selection: Show why certain models were chosen/skipped
    6. GPU Simulation: Compare CPU vs GPU model candidates
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import tools.detect_hardware as detect_hardware
from agent.chat_agent import ChatAgent
from agent.loop import run_arro

st.set_page_config(
    page_title="ARRO UI Test - Dashboard & Chat",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)


def _init_state() -> None:
    defaults = {
        "dashboard_result": None,
        "dashboard_ran": False,
        "chat_history": [],
        "chat_agent": None,
        "pending_message": None,
        "active_dataset": "airline",
        "custom_dataset_path": None,
        "test_mode": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _save_uploaded_dataset(uploaded_file) -> Optional[str]:
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix or ".csv"
    temp_dir = Path(tempfile.gettempdir()) / "arro_test_datasets"
    temp_dir.mkdir(parents=True, exist_ok=True)
    file_path = temp_dir / f"uploaded_{uploaded_file.name}"
    file_path.write_bytes(uploaded_file.getbuffer())
    return str(file_path)


def _validate_csv(file_path: str) -> tuple[bool, str]:
    try:
        df = pd.read_csv(file_path)
        if len(df) < 10:
            return False, "CSV must have at least 10 rows"
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if not numeric_cols:
            return False, "CSV must have at least one numeric column"
        return True, f"Valid CSV: {len(df)} rows, {len(numeric_cols)} numeric columns"
    except Exception as e:
        return False, f"Error reading CSV: {str(e)[:100]}"


def _build_forecast_chart(result: Dict[str, Any]) -> Optional[go.Figure]:
    y_train = result.get("y_train")
    y_pred = result.get("y_pred")
    if y_train is None or y_pred is None:
        return None

    hist_x = [str(x) for x in y_train.index]
    pred_x = [str(x) for x in y_pred.index]
    pred_x_rev = list(reversed(pred_x))

    sigma = 1.0
    lower80 = y_pred.values - 1.28 * sigma
    upper80 = y_pred.values + 1.28 * sigma
    lower95 = y_pred.values - 1.96 * sigma
    upper95 = y_pred.values + 1.96 * sigma

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_x, y=y_train.values, mode="lines", name="Historical", line=dict(color="#1f77b4", width=3)))
    fig.add_trace(go.Scatter(
        x=pred_x + pred_x_rev,
        y=list(upper95) + list(lower95[::-1]),
        fill="toself",
        fillcolor="rgba(255,165,0,0.12)",
        name="95% PI",
        hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=pred_x + pred_x_rev,
        y=list(upper80) + list(lower80[::-1]),
        fill="toself",
        fillcolor="rgba(255,165,0,0.22)",
        name="80% PI",
        hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(x=pred_x, y=y_pred.values, mode="lines", name="Forecast", line=dict(color="#ff8c00", width=3, dash="dash")))
    fig.update_layout(title="Forecast vs Historical", xaxis_title="Time", yaxis_title="Value", template="plotly_white")
    return fig


def _render_dashboard_tab() -> None:
    st.subheader("Dashboard - Single-Run Forecasting")
    st.caption("Configure dataset, horizon, and goal, then run ARRO")

    col1, col2 = st.columns(2)

    with col1:
        dataset_choice = st.selectbox("Dataset", ["airline", "retail_sales", "upload CSV"])
        horizon = st.slider("Forecast Horizon", 3, 24, 12)

    with col2:
        goal = st.text_input("Forecasting Goal", "Forecast the next period")
        mock_gpu = st.checkbox("Simulate GPU Mode", value=False)

    uploaded_file = None
    if dataset_choice == "upload CSV":
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file is not None:
            saved_path = _save_uploaded_dataset(uploaded_file)
            if saved_path:
                valid, msg = _validate_csv(saved_path)
                if valid:
                    st.session_state.custom_dataset_path = saved_path
                    st.session_state.active_dataset = saved_path
                    st.success(msg)
                else:
                    st.error(msg)
    elif dataset_choice == "retail_sales":
        st.session_state.active_dataset = "retail_sales"
    else:
        st.session_state.active_dataset = "airline"

    if st.button("▶ Run ARRO Agent", type="primary", use_container_width=True):
        dataset_name = (
            st.session_state.custom_dataset_path
            if dataset_choice == "upload CSV" and st.session_state.custom_dataset_path
            else dataset_choice
        )

        detect_hardware.MOCK_GPU = bool(mock_gpu)
        with st.spinner("⏳ ARRO is analyzing your data and evaluating models..."):
            try:
                st.session_state.dashboard_result = run_arro(
                    dataset_name=dataset_name,
                    horizon=int(horizon),
                    user_goal=goal,
                    verbose=False
                )
                st.session_state.dashboard_ran = True
                st.session_state.active_dataset = dataset_name
                st.success("✅ ARRO analysis complete!")
            except Exception as e:
                st.error(f"❌ Error: {str(e)[:200]}")

    if not st.session_state.dashboard_ran:
        st.info("👉 Click 'Run ARRO Agent' to start forecasting")
        return

    result = st.session_state.dashboard_result
    if not result or result.get("error"):
        st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
        return

    st.divider()
    st.subheader("📊 Results")

    hw = result.get("hardware", {})
    meta = result.get("metadata", {})
    season = result.get("seasonality", {})
    verification = result.get("verification", {})

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("💻 Hardware Tier", str(hw.get("recommended_tier", "-")).upper())
        st.metric("🔋 CPU Cores", hw.get("cpu_cores", "-"))
    with col2:
        st.metric("🏆 Winner Model", result.get("winner", "-"))
        st.metric("📈 MASE", f"{float(result.get('mase', 0)):.4f}" if result.get("mase") else "-")
    with col3:
        st.metric("📉 sMAPE", f"{float(result.get('smape_pct', 0)):.2f}%" if result.get("smape_pct") else "-")
        st.metric("✅ Verification", verification.get("verdict", "UNKNOWN"))

    chart_col, table_col = st.columns(2)
    with chart_col:
        st.write("**Forecast Chart**")
        fig = _build_forecast_chart(result)
        if fig:
            st.plotly_chart(fig, width="stretch")

    with table_col:
        st.write("**Model Evaluation Results**")
        rows = []
        for item in result.get("all_results", []):
            rows.append({
                "Model": item.get("name"),
                "MASE": f"{float(item.get('mase', 0)):.4f}" if item.get("mase") else "-",
                "sMAPE %": f"{float(item.get('smape_pct', 0)):.2f}" if item.get("smape_pct") else "-",
                "Winner": "★" if item.get("name") == result.get("winner") else ""
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Data Profile**")
        st.info(f"""
            **Length**: {meta.get('length')} observations  
            **Trend**: {meta.get('trend')}  
            **Seasonal**: {'YES — period ' + str(season.get('period')) if season.get('is_seasonal') else 'None'}
        """)
    with col2:
        st.write("**Hardware Note**")
        st.info(result.get("hardware_note", "No hardware note available."))

    with st.expander("📝 Generated Python Code"):
        st.code(result.get("sktime_code", "# Code unavailable"), language="python")


def _render_chat_tab() -> None:
    st.subheader("💬 Chat with ARRO")
    st.caption("Have a conversation about your time-series forecast")

    if st.session_state.chat_agent is None:
        st.session_state.chat_agent = ChatAgent()

    agent: ChatAgent = st.session_state.chat_agent
    if st.session_state.active_dataset and agent.last_dataset is None:
        agent.last_dataset = st.session_state.active_dataset

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.write(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                if msg.get("content"):
                    st.markdown(msg["content"])
                if msg.get("chart"):
                    st.plotly_chart(msg["chart"], width="stretch")
                if msg.get("table") is not None:
                    st.dataframe(msg["table"], width="stretch")
                if msg.get("code"):
                    st.code(msg["code"], language="python")

    if len(st.session_state.chat_history) == 0:
        st.info("💡 Try one of these starter messages:")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📈 Forecast retail sales 6 months"):
                st.session_state.pending_message = "forecast my retail sales for next 6 months"
                st.rerun()
            if st.button("✈️ Forecast airline 12 months"):
                st.session_state.pending_message = "forecast airline data 12 months"
                st.rerun()
        with col2:
            if st.button("🖥️ What if I had a GPU?"):
                st.session_state.pending_message = "what if i had a gpu?"
                st.rerun()
            if st.button("🐍 Show me the code"):
                st.session_state.pending_message = "show me the python code"
                st.rerun()

    pending = st.session_state.pending_message
    if pending:
        st.session_state.pending_message = None

    user_input = st.chat_input("Ask ARRO anything about forecasting...")
    if pending and not user_input:
        user_input = pending

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("🤔 ARRO is thinking..."):
            response = st.session_state.chat_agent.handle_message_for_ui(user_input)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response["text"],
            "chart": response.get("chart"),
            "table": response.get("table"),
            "code": response.get("code")
        })
        st.rerun()


def main() -> None:
    _init_state()

    st.title("🔮 ARRO Test Suite - Web UI")
    st.caption("Streamlit dashboard + chat interface with dataset upload")

    st.sidebar.title("ℹ️ About This Test")
    st.sidebar.markdown("""
        This test demonstrates ARRO's Streamlit UI:
        
        **Dashboard Tab**
        - Select built-in or upload dataset
        - Configure forecast horizon & goal
        - View hardware info & results
        - Download generated code
        
        **Chat Tab**
        - Conversational interface
        - GPU simulation queries
        - Model explanations
        - Code generation
        
        **Features**
        ✓ Hardware-aware selection
        ✓ Parallel evaluation
        ✓ Statistical verification
        ✓ Multi-dataset support
    """)

    st.sidebar.divider()
    st.sidebar.title("🧪 Test Options")
    verbose = st.sidebar.checkbox("Verbose Output", value=False)

    tab1, tab2 = st.tabs(["📊 Dashboard", "💬 Chat"])

    with tab1:
        _render_dashboard_tab()

    with tab2:
        _render_chat_tab()

    st.sidebar.divider()
    st.sidebar.markdown("""
        **Next Steps**
        1. Try the Dashboard with airline data
        2. Click \"Run ARRO Agent\"
        3. Switch to Chat tab and interact
        4. Upload your own CSV and forecast
    """)


if __name__ == "__main__":
    main()

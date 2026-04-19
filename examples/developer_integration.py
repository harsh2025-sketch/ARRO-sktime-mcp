"""Developer Integration Guide: Using ARRO + sktime-mcp in Your Project

This example shows how developers can integrate ARRO's forecasting pipeline
and sktime-mcp's model discovery into their own applications.

Use Cases:
    1. Add forecasting to a FastAPI backend
    2. Build a forecasting microservice
    3. Integrate into a larger ML pipeline
    4. Add smart model selection to existing code
    5. Create automated reporting systems

Key Concepts:
    - run_arro(): Main orchestration function
    - ChatAgent: Conversational interface
    - detect_hardware_tool(): Hardware profiling
    - Model Registry: Hardware-aware candidate selection
    - sktime-mcp: Dynamic model discovery (optional)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================================
# EXAMPLE 1: Basic Integration - Use ARRO in Your Code
# ============================================================================

def example_1_basic_integration():
    """Show how to call ARRO from your application."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Integration")
    print("="*70)
    
    from agent.loop import run_arro
    
    # Your data loading logic
    your_dataset = "airline"  # or path to CSV, or loaded pandas Series
    
    # Call ARRO
    result = run_arro(
        dataset_name=your_dataset,
        horizon=12,
        user_goal="Forecast for production use",
        verbose=False  # Set True for detailed output
    )
    
    # Extract what you need
    if not result.get("error"):
        print(f"\nWinner: {result['winner']}")
        print(f"MASE: {result['mase']:.4f}")
        print(f"sMAPE: {result['smape_pct']:.2f}%")
        print(f"Verification: {result.get('verification', {}).get('verdict')}")
        print(f"\nGenerated Code:\n{result['sktime_code']}")
        
        # Use the forecast
        forecast_values = result.get("y_pred")
        print(f"\nForecast (first 3 values): {forecast_values[:3].tolist()}")


# ============================================================================
# EXAMPLE 2: Conversational Interface - Chat-Based Forecasting
# ============================================================================

def example_2_conversational_interface():
    """Show how to use ChatAgent for conversational forecasting."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Conversational Interface")
    print("="*70)
    
    from agent.chat_agent import ChatAgent
    
    agent = ChatAgent()
    
    # Simulate a user conversation
    messages = [
        "forecast my retail sales for 6 months",
        "what if i had a gpu?",
        "show me the code",
    ]
    
    for msg in messages:
        print(f"\nUser: {msg}")
        response = agent.handle_message(msg)
        print(f"ARRO: {response.text[:200]}...")  # Truncate for demo
        
        if response.result and response.result.get("winner"):
            print(f"  → Winner: {response.result['winner']}")


# ============================================================================
# EXAMPLE 3: Hardware-Aware Integration
# ============================================================================

def example_3_hardware_aware():
    """Adapt forecasting based on available hardware."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Hardware-Aware Model Selection")
    print("="*70)
    
    from tools.detect_hardware import detect_hardware_tool
    from tools.model_registry import get_candidates
    
    # Detect available hardware
    hw = detect_hardware_tool()
    print(f"Detected: {hw['cpu_cores']} cores, {hw['ram_gb']}GB RAM")
    print(f"GPU: {hw.get('gpu_name') or 'Not detected'}")
    print(f"Assigned Tier: {hw['recommended_tier'].upper()}")
    
    # Get models for this hardware tier
    candidates_seasonal = get_candidates(tier=hw["recommended_tier"], is_seasonal=True)
    candidates_nonseasonal = get_candidates(tier=hw["recommended_tier"], is_seasonal=False)
    
    print(f"\nModels for seasonal data: {', '.join(candidates_seasonal)}")
    print(f"Models for non-seasonal data: {', '.join(candidates_nonseasonal)}")


# ============================================================================
# EXAMPLE 4: Custom FastAPI Endpoint
# ============================================================================

def example_4_fastapi_endpoint():
    """Show FastAPI integration example (code only, not runnable here)."""
    print("\n" + "="*70)
    print("EXAMPLE 4: FastAPI Endpoint")
    print("="*70)
    
    code = """
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from agent.loop import run_arro
import pandas as pd

app = FastAPI()

class ForecastRequest(BaseModel):
    dataset_name: str
    horizon: int
    goal: str = "Forecast for business planning"

@app.post("/forecast/")
async def forecast(request: ForecastRequest):
    result = run_arro(
        dataset_name=request.dataset_name,
        horizon=request.horizon,
        user_goal=request.goal,
        verbose=False
    )
    
    return {
        "winner": result.get("winner"),
        "mase": result.get("mase"),
        "smape_pct": result.get("smape_pct"),
        "verification": result.get("verification"),
        "code": result.get("sktime_code"),
        "forecast": result.get("y_pred").tolist() if result.get("y_pred") is not None else None
    }

@app.post("/forecast/upload/")
async def forecast_upload(file: UploadFile = File(...), horizon: int = 12):
    # Save uploaded CSV
    contents = await file.read()
    with open(f"/tmp/{file.filename}", "wb") as f:
        f.write(contents)
    
    # Run ARRO
    result = run_arro(
        dataset_name=f"/tmp/{file.filename}",
        horizon=horizon,
        user_goal="Forecast uploaded data",
        verbose=False
    )
    
    return result
"""
    
    print("\nFastAPI app with ARRO endpoints:")
    print(code)


# ============================================================================
# EXAMPLE 5: Data Pipeline Integration
# ============================================================================

def example_5_data_pipeline():
    """Show integration into a data processing pipeline."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Data Pipeline Integration")
    print("="*70)
    
    from agent.loop import run_arro
    import pandas as pd
    
    # Simulate: ETL Pipeline → ARRO → Reporting
    
    print("\n1. Extract: Loading data from source...")
    # In real scenario: df = load_from_database() or api_call()
    df = pd.read_csv("data/retail_sales.csv", parse_dates=["date"])
    print(f"   → Loaded {len(df)} records")
    
    print("\n2. Transform: Validating and preprocessing...")
    df = df[df["sales"] > 0]  # Remove anomalies
    print(f"   → {len(df)} valid records")
    
    print("\n3. Forecast: Running ARRO...")
    result = run_arro(
        dataset_name="retail_sales",
        horizon=6,
        user_goal="Pipeline forecasting",
        verbose=False
    )
    
    print(f"   → Model: {result['winner']}")
    print(f"   → Accuracy: {result['smape_pct']:.2f}%")
    
    print("\n4. Report: Generating output...")
    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "model": result["winner"],
        "accuracy": float(result["smape_pct"]),
        "forecast": result["y_pred"].tolist() if result.get("y_pred") is not None else None,
        "status": "SUCCESS" if not result.get("error") else "FAILED"
    }
    
    print(f"   → Report: {json.dumps(report, indent=2)}")


# ============================================================================
# EXAMPLE 6: Advanced - Using sktime-mcp for Dynamic Model Discovery
# ============================================================================

def example_6_sktime_mcp_integration():
    """Show how to enable dynamic model discovery via sktime-mcp."""
    print("\n" + "="*70)
    print("EXAMPLE 6: sktime-mcp Integration (Dynamic Model Discovery)")
    print("="*70)
    
    code = """
# Enable sktime-mcp in tools/model_registry.py:
# Change: MCP_ENABLED = False
# To:     MCP_ENABLED = True

# Then ARRO will automatically:
# 1. Connect to sktime-mcp server
# 2. Discover all installed forecasting models
# 3. Filter by hardware tier and data characteristics
# 4. Return dynamic candidate list

# Example: If you install NHiTS, TFT, LSTM, etc., 
# they will automatically appear in ARRO's model registry

from tools.model_registry import get_candidates

# Static registry (default)
static_candidates = get_candidates(tier="deep_learning", is_seasonal=True)
print(f"Static candidates: {static_candidates}")

# With sktime-mcp enabled:
# Returns: ['AutoARIMA', 'ETS', 'NHiTSForecaster', 'TemporalFusionTransformer', ...]
# (if installed and available)
"""
    
    print("\nDynamic Model Discovery with sktime-mcp:")
    print(code)


# ============================================================================
# EXAMPLE 7: Batch Processing
# ============================================================================

def example_7_batch_processing():
    """Show batch forecasting for multiple datasets."""
    print("\n" + "="*70)
    print("EXAMPLE 7: Batch Processing")
    print("="*70)
    
    from agent.loop import run_arro
    
    datasets = [
        {"name": "airline", "horizon": 12},
        {"name": "retail_sales", "horizon": 6},
    ]
    
    results_summary = []
    
    for dataset_config in datasets:
        print(f"\nProcessing: {dataset_config['name']}...")
        
        result = run_arro(
            dataset_name=dataset_config["name"],
            horizon=dataset_config["horizon"],
            user_goal=f"Batch forecast for {dataset_config['name']}",
            verbose=False
        )
        
        summary = {
            "dataset": dataset_config["name"],
            "horizon": dataset_config["horizon"],
            "winner": result.get("winner"),
            "mase": float(result.get("mase", 0)),
            "smape_pct": float(result.get("smape_pct", 0)),
            "status": "SUCCESS" if not result.get("error") else "FAILED"
        }
        
        results_summary.append(summary)
        print(f"  ✓ Model: {summary['winner']}, MASE: {summary['mase']:.4f}")
    
    # Export batch results
    print("\n📊 Batch Processing Summary:")
    for res in results_summary:
        print(f"  {res['dataset']:20} → {res['winner']:20} (MASE: {res['mase']:.4f})")


# ============================================================================
# EXAMPLE 8: Error Handling & Robustness
# ============================================================================

def example_8_error_handling():
    """Show proper error handling in production code."""
    print("\n" + "="*70)
    print("EXAMPLE 8: Error Handling & Robustness")
    print("="*70)
    
    from agent.loop import run_arro
    import logging
    
    logger = logging.getLogger(__name__)
    
    def safe_forecast(dataset: str, horizon: int, max_retries: int = 3) -> Dict[str, Any]:
        """Production-ready forecasting with error handling."""
        for attempt in range(max_retries):
            try:
                logger.info(f"Attempt {attempt + 1}: Forecasting {dataset}...")
                
                result = run_arro(
                    dataset_name=dataset,
                    horizon=horizon,
                    user_goal="Production forecast",
                    verbose=False
                )
                
                if result.get("error"):
                    logger.warning(f"ARRO error: {result['error']}")
                    if attempt < max_retries - 1:
                        continue
                    return {"status": "FAILED", "error": result.get("error")}
                
                logger.info(f"Success: {result['winner']}")
                return {
                    "status": "SUCCESS",
                    "winner": result["winner"],
                    "mase": float(result["mase"]),
                    "forecast": result["y_pred"].tolist() if result.get("y_pred") is not None else None
                }
                
            except Exception as e:
                logger.error(f"Exception on attempt {attempt + 1}: {str(e)}")
                if attempt < max_retries - 1:
                    continue
                return {"status": "ERROR", "error": str(e)}
        
        return {"status": "FAILED_ALL_RETRIES"}
    
    # Usage
    result = safe_forecast("airline", 12)
    print(f"\nResult: {result['status']}")
    if result["status"] == "SUCCESS":
        print(f"Model: {result['winner']}, MASE: {result['mase']:.4f}")


# ============================================================================
# Main: Run All Examples
# ============================================================================

def main():
    print("\n" + "█"*70)
    print("█  Developer Integration Guide: ARRO + sktime-mcp")
    print("█"*70)
    
    print("\nThis guide shows 8 integration patterns:\n")
    print("1️⃣  Basic Integration - Call ARRO from your code")
    print("2️⃣  Conversational Interface - Chat-based forecasting")
    print("3️⃣  Hardware-Aware Selection - Adapt to available resources")
    print("4️⃣  FastAPI Endpoint - Build a forecasting microservice")
    print("5️⃣  Data Pipeline Integration - ETL → ARRO → Report")
    print("6️⃣  sktime-mcp - Dynamic model discovery")
    print("7️⃣  Batch Processing - Forecast multiple datasets")
    print("8️⃣  Error Handling - Production-ready robustness\n")
    
    # Run all examples
    try:
        example_1_basic_integration()
        example_2_conversational_interface()
        example_3_hardware_aware()
        example_4_fastapi_endpoint()
        example_5_data_pipeline()
        example_6_sktime_mcp_integration()
        example_7_batch_processing()
        example_8_error_handling()
    except Exception as e:
        print(f"\n⚠️ Error in examples: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "█"*70)
    print("█  Integration Complete!")
    print("█"*70)
    print("\nNext Steps:")
    print("  1. Choose the pattern that matches your use case")
    print("  2. Copy the code and adapt to your project")
    print("  3. Refer to ARRO_OVERVIEW.md for full API documentation")
    print("  4. Contact: ESoC 2026 team for support")
    print()


if __name__ == "__main__":
    main()

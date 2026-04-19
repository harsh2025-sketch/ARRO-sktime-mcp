"""Main orchestration loop for ARRO agent execution."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from agent.ollama_client import call_ollama
from agent.prompts import planning_prompt, reflection_prompt, refinement_prompt
from tools.detect_hardware import detect_hardware_tool
from tools.evaluator import evaluate_parallel, get_evaluation_errors
from tools.model_registry import SKIPPED_WITHOUT_GPU, get_candidates, get_registry_source, get_skipped
from tools.ts_diagnostics import check_structural_break, detect_seasonality, extract_metadata
from tools.verify_quality import verify_forecast_quality
from utils.ascii_art import (
    print_candidates,
    print_correction,
    print_evaluation_result,
    print_final_result,
    print_llm_thought,
    print_step,
    print_tool_call,
    print_verification,
)
from utils.trace import ReasoningTrace


def _load_dataset(dataset_name: str) -> pd.Series:
    """Load built-in airline data or user CSV as a univariate series."""
    if dataset_name == "airline":
        from sktime.datasets import load_airline

        return load_airline()

    if dataset_name == "retail_sales":
        from pathlib import Path

        csv_path = Path(__file__).parent.parent / "data" / "retail_sales.csv"
        df = pd.read_csv(csv_path, parse_dates=["date"])
        df = df.set_index("date")
        df.index = pd.DatetimeIndex(df.index).to_period("M")
        return df["sales"].astype(float)

    try:
        df = pd.read_csv(dataset_name)
    except Exception:
        try:
            from pathlib import Path

            csv_path = Path(__file__).parent.parent / dataset_name
            df = pd.read_csv(csv_path)
        except Exception:
            from sktime.datasets import load_airline

            return load_airline()

    # Promote first datetime-like column to index when available.
    datetime_col = None
    for col in df.columns:
        converted = pd.to_datetime(df[col], errors="coerce")
        if converted.notna().mean() > 0.8:
            datetime_col = col
            break

    if datetime_col is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
        df = df.set_index(datetime_col)

    if df.index.name is not None and not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, errors="coerce")
        except Exception:
            pass

    if isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = df.index.to_period("M")
        except Exception:
            pass

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        raise ValueError("CSV must contain at least one numeric column for forecasting.")

    y = df[numeric_cols[0]].copy()
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(y) < 10:
        raise ValueError("Series too short after cleaning; need at least 10 points.")
    return y


def generate_sktime_code(model_name: str, horizon: int) -> str:
    """Generate copy-paste sktime code for the selected winning model."""
    try:
        import_map = {
            "AutoARIMA": "from sktime.forecasting.arima import AutoARIMA",
            "ExponentialSmoothing": "from sktime.forecasting.exp_smoothing import ExponentialSmoothing",
            "ThetaForecaster": "from sktime.forecasting.theta import ThetaForecaster",
            "NaiveForecaster": "from sktime.forecasting.naive import NaiveForecaster",
            "DirectTabularRegressionForecaster": (
                "from sktime.forecasting.compose import DirectTabularRegressionForecaster"
            ),
        }

        model_import = import_map.get(model_name, "from sktime.registry import all_estimators")

        if model_name in import_map:
            model_init = f"model = {model_name}()"
        else:
            model_init = (
                "estimators = all_estimators(estimator_types='forecaster', return_names=True)\n"
                f"model_cls = next(e[1] for e in estimators if e[0] == '{model_name}')\n"
                "model = model_cls()"
            )

        return (
            "import pandas as pd\n"
            "from sktime.datasets import load_airline\n"
            "from sktime.forecasting.model_selection import temporal_train_test_split\n"
            "from sktime.forecasting.base import ForecastingHorizon\n"
            f"{model_import}\n\n"
            "y = load_airline()\n"
            f"horizon = {int(horizon)}\n"
            "y_train, y_test = temporal_train_test_split(y, test_size=horizon)\n"
            "fh = ForecastingHorizon(y_test.index, is_relative=False)\n"
            f"{model_init}\n"
            "model.fit(y_train, fh=fh)\n"
            "y_pred = model.predict(fh=fh)\n"
            "print(y_pred.head())\n"
        )
    except Exception as e:
        return (
            "# Fallback code due to generation issue\n"
            f"# Error: {str(e)[:120]}\n"
            "from sktime.datasets import load_airline\n"
            "from sktime.forecasting.naive import NaiveForecaster\n"
            "y = load_airline()\n"
            "model = NaiveForecaster()\n"
        )


def run_arro(
    dataset_name: str = "airline",
    horizon: int = 12,
    user_goal: str = "Forecast the next period",
    verbose: bool = True,
    trace_obj: ReasoningTrace | None = None,
    dataset: str | None = None,
) -> Dict[str, Any]:
    """Run full ARRO pipeline and return complete result payload."""
    if dataset is not None:
        dataset_name = dataset

    trace = trace_obj if trace_obj is not None else ReasoningTrace()
    verify: Dict[str, Any] = {
        "verdict": "FAIL",
        "reason": "Verification was not executed.",
        "action": "refinement_loop",
        "hint": "Evaluation did not produce a valid forecast.",
    }

    try:
        # STEP 1 - Hardware detection.
        hw = detect_hardware_tool()
        trace.log_tool_call("detect_hardware_tool", hw)
        trace.log_step("hardware", hw)
        if verbose:
            print_step(1, "Environment Audit", "done")
            print_tool_call("detect_hardware_tool", hw)

        # STEP 2 - Data loading.
        y = _load_dataset(dataset_name)
        trace.log_step("data_loaded", {"dataset": dataset_name, "length": len(y)})
        trace.log_tool_call("load_dataset", {"dataset": dataset_name, "length": len(y)})
        if verbose:
            print_step(2, "Dataset Loaded", "done")
            print_tool_call("load_dataset", {"dataset": dataset_name, "length": len(y)})

        # STEP 3 - Data intelligence.
        meta = extract_metadata(y)
        season = detect_seasonality(y)
        sbreak = check_structural_break(y)

        trace.log_tool_call("extract_metadata", meta)
        trace.log_tool_call("detect_seasonality", season)
        trace.log_tool_call("check_structural_break", sbreak)
        trace.log_step("data_intelligence", {"metadata": meta, "seasonality": season, "structural_break": sbreak})

        if verbose:
            print_step(3, "Data Intelligence", "done")
            print_tool_call("extract_metadata", meta)
            print_tool_call("detect_seasonality", season)
            print_tool_call("check_structural_break", sbreak)

        # STEP 4 - Hardware-constrained planning.
        tier = hw.get("recommended_tier", "lightweight")
        is_seasonal = bool(season.get("is_seasonal", False))
        candidates = get_candidates(tier, is_seasonal)
        skipped = get_skipped(tier)
        registry_source = get_registry_source()

        plan_prompt = planning_prompt(
            hw,
            meta,
            season,
            sbreak,
            candidates,
            skipped,
            user_goal,
        )
        planning_thought = call_ollama(plan_prompt)

        trace.log_tool_call(
            "get_candidates",
            {
                "tier": tier,
                "is_seasonal": is_seasonal,
                "candidates": candidates,
                "registry_source": registry_source,
            },
        )
        trace.log_tool_call("get_skipped", {"tier": tier, "skipped": skipped})
        trace.log_llm_thought(planning_thought)
        trace.log_step("plan", {"candidates": candidates, "skipped": skipped, "thought": planning_thought})

        if verbose:
            print_step(4, "Hardware-Constrained Planning", "done")
            print_candidates(candidates, skipped)
            print_llm_thought(planning_thought)

        # STEP 5 - Parallel evaluation.
        results = evaluate_parallel(candidates, y, horizon)
        errored = get_evaluation_errors()
        all_results = list(results) + list(errored)

        trace.log_tool_call("evaluate_parallel", {"successful": len(results), "errored": len(errored)})
        trace.log_step("evaluation", {"successful": results, "errored": errored})

        if verbose:
            print_step(5, "Parallel Evaluation", "done" if results else "fail")
            for r in results:
                print_evaluation_result(r["name"], r.get("mase"), r.get("smape_pct"), is_winner=False)
            for r in errored:
                print_tool_call(f"evaluation_error:{r.get('name')}", r)

        if not results:
            return {
                "error": "No successful model evaluations.",
                "hardware": hw,
                "tier": tier,
                "metadata": meta,
                "seasonality": season,
                "structural_break": sbreak,
                "candidates": candidates,
                "skipped": skipped,
                "all_results": all_results,
                "trace": trace.get_full_trace(),
            }

        # STEP 6 - Statistical verification + refinement.
        winner_result = results[0] if results else None
        max_refinement_rounds = 2
        refinement_round = 0
        verification_caveat = False

        while refinement_round <= max_refinement_rounds:
            if winner_result is None:
                break

            verify = verify_forecast_quality(
                winner_result["y_train"],
                winner_result["y_test"],
                winner_result["y_pred"],
            )
            trace.log_tool_call("verify_forecast_quality", verify)
            trace.log_step("verification", {"winner": winner_result["name"], "verification": verify})

            if verbose:
                print_step(6, "Statistical Verification", "done" if verify.get("verdict") == "PASS" else "fail")
                print_verification(verify)

            if verify.get("verdict") == "PASS":
                break

            refinement_round += 1
            if refinement_round > max_refinement_rounds:
                verification_caveat = True
                verify["reason"] = (
                    f"{verify.get('reason')} Verification failed after 2 refinement rounds. "
                    "Result shown with warning."
                )
                break

            remaining = [r for r in results if r["name"] != winner_result["name"]]
            refinement_msg = call_ollama(
                refinement_prompt(
                    failed_model=winner_result["name"],
                    reason=verify.get("reason", "Verification failed"),
                    hint=verify.get("hint", "Try next best model"),
                    remaining_candidates=[r["name"] for r in remaining],
                    round_number=refinement_round,
                )
            )
            trace.log_correction(verify.get("hint", "Try next model"), refinement_round)
            trace.log_llm_thought(refinement_msg)

            if verbose:
                print_correction(verify.get("hint", "Try next model"), refinement_round)
                print_llm_thought(refinement_msg)

            if remaining:
                winner_result = remaining[0]
            else:
                verification_caveat = True
                break

        if not winner_result:
            winner_result = min(
                [r for r in results if r.get("mase") is not None],
                key=lambda x: x["mase"],
                default=results[0] if results else None,
            )

        if winner_result is None:
            return {
                "error": "Unable to determine winner after verification loop.",
                "hardware": hw,
                "tier": tier,
                "metadata": meta,
                "seasonality": season,
                "structural_break": sbreak,
                "candidates": candidates,
                "skipped": skipped,
                "all_results": all_results,
                "verification": verify,
                "trace": trace.get_full_trace(),
            }

        # STEP 7 - Output generation.
        code = generate_sktime_code(winner_result["name"], horizon)

        if tier != "deep_learning":
            hardware_note = (
                f"On GPU hardware, {', '.join(SKIPPED_WITHOUT_GPU[:2])} "
                "would also be evaluated as additional candidates."
            )
        else:
            hardware_note = "Running on optimal hardware tier for this dataset."

        reflection_msg = call_ollama(
            reflection_prompt(
                winner=winner_result["name"],
                mase=winner_result["mase"],
                smape=winner_result["smape_pct"],
                hardware=hw,
                all_results=all_results,
                verification=verify,
            )
        )

        trace.log_llm_thought(reflection_msg)
        trace.set_winner(
            winner_result["name"],
            float(winner_result["mase"]),
            float(winner_result["smape_pct"]),
        )
        trace.set_code(code)
        trace.set_hardware_note(hardware_note)
        trace.log_step("final_result", {"winner": winner_result["name"], "mase": winner_result["mase"], "smape_pct": winner_result["smape_pct"]})

        if verbose:
            print_step(7, "Final Result", "done")
            print_llm_thought(reflection_msg)
            print_evaluation_result(
                winner_result["name"],
                winner_result.get("mase"),
                winner_result.get("smape_pct"),
                is_winner=True,
            )
            print_final_result(
                winner_result["name"],
                float(winner_result["mase"]),
                float(winner_result["smape_pct"]),
                hardware_note,
                code,
            )

        return {
            "winner": winner_result["name"],
            "mase": winner_result["mase"],
            "smape_pct": winner_result["smape_pct"],
            "hardware": hw,
            "tier": tier,
            "metadata": meta,
            "seasonality": season,
            "structural_break": sbreak,
            "candidates": candidates,
            "skipped": skipped,
            "all_results": all_results,
            "verification": verify,
            "verification_verdict": verify.get("verdict"),
            "verification_caveat": verification_caveat,
            "refinement_rounds": refinement_round,
            "planning_thought": planning_thought,
            "reflection_thought": reflection_msg,
            "hardware_note": hardware_note,
            "sktime_code": code,
            "leaderboard": [
                {
                    "name": r.get("name"),
                    "mase": r.get("mase"),
                    "smape": r.get("smape_pct"),
                    "mae": r.get("mae"),
                    "error": r.get("error"),
                }
                for r in all_results
            ],
            "y_train": winner_result.get("y_train"),
            "y_test": winner_result.get("y_test"),
            "y_pred": winner_result.get("y_pred"),
            "trace": trace.get_full_trace(),
        }

    except Exception as e:
        trace.log_step("fatal_error", {"error": str(e)[:200]})
        return {
            "error": str(e)[:200],
            "verification": verify,
            "trace": trace.get_full_trace(),
        }

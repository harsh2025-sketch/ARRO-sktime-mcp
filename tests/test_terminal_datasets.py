"""Test ARRO Terminal with Multiple Datasets

This test demonstrates ARRO terminal functionality across different datasets,
showing how the system adapts to different data profiles and hardware constraints.

Usage:
    python tests/test_terminal_datasets.py [--mock-gpu] [--verbose]

Tests:
    1. Airline dataset (144 observations, strong seasonality)
    2. Retail Sales dataset (36 observations, seasonal + trend)
    3. GPU simulation mode (shows which models would be added with GPU)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.loop import run_arro
import tools.detect_hardware as detect_hardware
from utils.ascii_art import print_banner

console = Console()


def print_test_header(test_name: str, dataset: str, horizon: int, mock_gpu: bool) -> None:
    header = (
        f"Dataset: {dataset}\n"
        f"Horizon: {horizon}\n"
        f"Mock GPU: {'Yes' if mock_gpu else 'No'}\n"
        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    console.print(Panel(header, title=test_name, border_style="cyan", expand=False))


def print_results_summary(result: dict, test_num: int) -> None:
    if result.get("error"):
        console.print(Panel(f"[red]Error: {result['error']}", title=f"Test {test_num} Result", border_style="red"))
        return

    hardware = result.get("hardware", {})
    metadata = result.get("metadata", {})
    seasonality = result.get("seasonality", {})
    candidates = result.get("candidates", [])
    skipped = result.get("skipped", [])
    winner = result.get("winner")
    mase = result.get("mase")
    smape = result.get("smape_pct")
    verdict = (result.get("verification") or {}).get("verdict", "UNKNOWN")

    table = Table(title=f"Test {test_num}: Results Summary", border_style="green")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")

    table.add_row("Hardware Tier", str(hardware.get("recommended_tier", "-")).upper())
    table.add_row("CPU Cores", str(hardware.get("cpu_cores", "-")))
    table.add_row("GPU Available", "Yes" if hardware.get("gpu_available") else "No")
    table.add_row("", "")
    table.add_row("Data Length", str(metadata.get("length", "-")))
    table.add_row("Data Trend", str(metadata.get("trend", "-")))
    table.add_row("Seasonal", "Yes" if seasonality.get("is_seasonal") else "No")
    if seasonality.get("is_seasonal"):
        table.add_row("Seasonal Period", str(seasonality.get("period", "-")))
    table.add_row("", "")
    table.add_row("Models Tested", str(len(candidates)) if candidates else "0")
    table.add_row("Models Skipped", str(len(skipped)) if skipped else "0")
    table.add_row("", "")
    table.add_row("Winner", str(winner))
    table.add_row("MASE", f"{float(mase):.4f}" if mase else "-")
    table.add_row("sMAPE", f"{float(smape):.2f}%" if smape else "-")
    table.add_row("Verification", str(verdict))

    console.print(table)


def print_model_comparison(results: list[dict]) -> None:
    table = Table(title="Model Comparison Across Tests", border_style="magenta")
    table.add_column("Test", style="bold yellow")
    table.add_column("Dataset", style="cyan")
    table.add_column("Winner", style="bold green")
    table.add_column("MASE", style="white")
    table.add_column("sMAPE %", style="white")
    table.add_column("Tier", style="blue")

    for i, result in enumerate(results, 1):
        if not result.get("error"):
            dataset = result.get("metadata", {}).get("length", "?")
            hw_tier = result.get("hardware", {}).get("recommended_tier", "-")
            table.add_row(
                str(i),
                f"{dataset} obs",
                str(result.get("winner", "-")),
                f"{float(result.get('mase', 0)):.4f}" if result.get("mase") else "-",
                f"{float(result.get('smape_pct', 0)):.2f}" if result.get("smape_pct") else "-",
                hw_tier.upper(),
            )

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="ARRO Terminal Multi-Dataset Test")
    parser.add_argument("--mock-gpu", action="store_true", help="Enable mock GPU mode")
    parser.add_argument("--verbose", action="store_true", help="Show verbose output")
    args = parser.parse_args()

    console.clear()
    print_banner()

    console.print(Panel(
        "ARRO Terminal Test Suite - Multiple Datasets\n\n"
        "This test runs ARRO across different datasets to demonstrate:\n"
        "✓ Hardware-aware model selection\n"
        "✓ Adaptation to different data profiles\n"
        "✓ GPU simulation capability",
        border_style="cyan",
        title="Test Overview"
    ))

    detect_hardware.MOCK_GPU = bool(args.mock_gpu)

    tests = [
        {"name": "Test 1: Airline Data (Large, Seasonal)", "dataset": "airline", "horizon": 12},
        {"name": "Test 2: Retail Sales (Small, Seasonal + Trend)", "dataset": "retail_sales", "horizon": 6},
        {"name": "Test 3: Airline GPU Simulation", "dataset": "airline", "horizon": 12, "mock_gpu": True},
    ]

    results = []

    for i, test in enumerate(tests, 1):
        test_name = test["name"]
        dataset = test["dataset"]
        horizon = test["horizon"]
        test_mock_gpu = test.get("mock_gpu", args.mock_gpu)

        detect_hardware.MOCK_GPU = bool(test_mock_gpu)

        console.print()
        console.rule(f"[bold cyan]{test_name}[/bold cyan]")
        print_test_header(test_name, dataset, horizon, test_mock_gpu)

        try:
            with console.status("[bold cyan]Running ARRO...", spinner="dots"):
                result = run_arro(
                    dataset_name=dataset,
                    horizon=int(horizon),
                    user_goal=f"Forecast {dataset} for next {horizon} periods",
                    verbose=args.verbose,
                )
            results.append(result)
            print_results_summary(result, i)

            if result.get("sktime_code") and args.verbose:
                console.print(Panel(result["sktime_code"], title="Generated sktime Code", border_style="cyan", expand=False))

        except Exception as e:
            console.print(Panel(f"[red]Test {i} failed: {str(e)[:200]}", border_style="red"))
            results.append({"error": str(e)[:200]})

    console.print()
    console.rule("[bold cyan]Summary[/bold cyan]")
    print_model_comparison(results)

    successful = sum(1 for r in results if not r.get("error"))
    failed = len(results) - successful
    console.print(Panel(
        f"[bold green]✓ {successful} tests passed[/bold green]\n"
        f"[bold red]✗ {failed} tests failed[/bold red]",
        title="Final Results",
        border_style="green" if failed == 0 else "yellow"
    ))

    console.print(Panel(
        "Next steps:\n"
        "1. Run terminal chat: python chat_demo.py\n"
        "2. Start web UI: streamlit run app.py\n"
        "3. Integrate into your project: from agent.loop import run_arro",
        title="Continue",
        border_style="cyan"
    ))


if __name__ == "__main__":
    main()

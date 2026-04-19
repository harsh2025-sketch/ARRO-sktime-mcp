"""Terminal entry point for ARRO demo runs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from agent.loop import run_arro
from agent.ollama_client import check_ollama_running
from utils.ascii_art import print_banner

console = Console()


def main() -> None:
    """Parse CLI arguments and execute ARRO end-to-end in terminal mode."""
    parser = argparse.ArgumentParser(description="ARRO terminal demo")
    parser.add_argument("--dataset", default="airline", help="Dataset name or CSV path")
    parser.add_argument("--horizon", default=12, type=int, help="Forecast horizon")
    parser.add_argument("--goal", default="Forecast the next period", help="User goal")
    parser.add_argument("--mock-gpu", action="store_true", help="Enable mock GPU hardware mode")
    args = parser.parse_args()

    # Wire mock flag into hardware detector module state.
    import tools.detect_hardware as detect_hardware

    detect_hardware.MOCK_GPU = bool(args.mock_gpu)

    console.clear()
    print_banner()

    with console.status("[bold cyan]Initializing ARRO...", spinner="dots"):
        time.sleep(0.2)

    ollama_ok = check_ollama_running()
    if ollama_ok:
        console.print(Text("✓ Ollama detected (local)", style="bold green"))
    else:
        console.print(
            Panel(
                "Ollama not detected. Using rule-based planning. Install Ollama for LLM reasoning: https://ollama.ai",
                border_style="yellow",
                title="Warning",
            )
        )

    with console.status("[bold cyan]Loading sktime registry...", spinner="line"):
        t0 = time.perf_counter()
        from sktime.registry import all_estimators

        _ = all_estimators(estimator_types="forecaster", return_names=True)
        ms = (time.perf_counter() - t0) * 1000.0

    console.print(Text(f"✓ Loading sktime registry... [{ms:.2f} ms, warm]", style="bold green"))
    console.print(Text("✓ Ready.", style="bold green"))
    console.rule("[cyan]ARRO Run")

    config_text = (
        f"Goal: {args.goal}\n"
        f"Dataset: {args.dataset}\n"
        f"Horizon: {args.horizon}{' months' if args.dataset == 'airline' else ''}\n"
        f"Mock GPU: {args.mock_gpu}"
    )
    console.print(Panel(config_text, title="Run Configuration", border_style="cyan"))

    result = run_arro(
        dataset_name=args.dataset,
        horizon=int(args.horizon),
        user_goal=args.goal,
        verbose=True,
    )

    trace_path = Path("arro_trace.json")
    with trace_path.open("w", encoding="utf-8") as f:
        json.dump(result.get("trace", {}), f, indent=2, default=str)

    console.print(Text("Full trace saved to arro_trace.json", style="bold green"))


if __name__ == "__main__":
    main()

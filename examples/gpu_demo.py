"""GPU-mocked ARRO demo script."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.detect_hardware as detect_hardware
from agent.loop import run_arro


console = Console()


def main() -> None:
    """Run ARRO in mocked GPU simulation mode."""
    detect_hardware.MOCK_GPU = True
    console.print("This demo simulates GPU hardware (mocked).", style="bold yellow")
    result = run_arro(dataset_name="airline", horizon=12, user_goal="Forecast the next period", verbose=True)
    candidates = result.get("candidates", [])
    has_neural = any(name in candidates for name in ["NHiTSModel", "TFTModel"])
    console.print(f"Deep-learning candidates: {candidates}", style="bold cyan")
    console.print(f"NHiTS/TFT present: {has_neural}", style="bold green" if has_neural else "bold red")
    console.print(f"Completed. Winner: {result.get('winner')}", style="bold green")


if __name__ == "__main__":
    main()

"""CPU-only ARRO demo script."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.detect_hardware as detect_hardware
from agent.loop import run_arro


console = Console()


def main() -> None:
    """Run ARRO in CPU-only simulation mode."""
    detect_hardware.MOCK_GPU = False
    console.print("This demo simulates CPU-only hardware.", style="bold yellow")
    result = run_arro(dataset_name="airline", horizon=12, user_goal="Forecast the next period", verbose=True)
    console.print(f"Completed. Winner: {result.get('winner')}", style="bold green")


if __name__ == "__main__":
    main()

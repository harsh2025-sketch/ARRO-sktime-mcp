"""Rich terminal visualization utilities for ARRO."""

from __future__ import annotations

from typing import Dict, List, Optional

from rich import box
from rich.align import Align
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


def print_banner() -> None:
    """Print the ARRO ASCII banner."""
    banner = (
        "    █████╗ ██████╗ ██████╗  ██████╗\n"
        "   ██╔══██╗██╔══██╗██╔══██╗██╔═══██╗\n"
        "   ███████║██████╔╝██████╔╝██║   ██║\n"
        "   ██╔══██║██╔══██╗██╔══██╗██║   ██║\n"
        "   ██║  ██║██║  ██║██║  ██║╚██████╔╝\n"
        "   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝\n\n"
        "   Agentic Resource & Runtime Orchestrator\n"
        "   Powered by sktime-mcp | ESoC 2026"
    )
    console.print(Panel(Align.center(Text(banner, style="bold cyan")), border_style="cyan", box=box.ROUNDED))


def print_step(step_number: int, step_name: str, status: str = "running") -> None:
    """Print a formatted step status line."""
    status_style = {"running": "yellow", "done": "green", "fail": "red"}.get(status, "white")
    status_text = status.upper()
    title = f"Step {step_number}: {step_name}"
    body = Text.assemble((title, "bold cyan"), "\n", (f"Status: {status_text}", status_style))
    console.print(Panel(body, border_style=status_style, box=box.ROUNDED))


def print_tool_call(tool_name: str, key_values: Dict) -> None:
    """Render a tool call result in a table."""
    table = Table(title=f"Tool Call: {tool_name}", box=box.SIMPLE_HEAVY, title_style="bold blue")
    table.add_column("Key", style="bold blue")
    table.add_column("Value", style="white")
    for key, value in key_values.items():
        table.add_row(str(key), str(value))
    console.print(table)


def print_llm_thought(thought: str) -> None:
    """Render LLM thought in a panel."""
    console.print(Panel(thought, title="LLM Thought", title_align="left", border_style="cyan", box=box.ROUNDED))


def print_candidates(selected: List[str], skipped: List[str]) -> None:
    """Print selected and skipped model candidates."""
    table = Table(title="Candidate Selection", box=box.MINIMAL_DOUBLE_HEAD)
    table.add_column("Type", style="bold cyan")
    table.add_column("Models", style="white")
    table.add_row("Selected", ", ".join(selected) if selected else "None")
    table.add_row("Skipped", ", ".join(skipped) if skipped else "None")
    console.print(table)


def print_evaluation_result(name: str, mase: Optional[float], smape: Optional[float], is_winner: bool = False) -> None:
    """Print one model evaluation row."""
    style = "green" if is_winner else "white"
    marker = "🏆 " if is_winner else ""
    text = Text(f"{marker}{name} | MASE={mase if mase is not None else 'NA'} | sMAPE={smape if smape is not None else 'NA'}%", style=style)
    console.print(Panel(text, border_style=style, box=box.SQUARE))


def print_verification(result: Dict) -> None:
    """Print statistical verification result."""
    verdict = result.get("verdict", "UNKNOWN")
    color = "green" if verdict == "PASS" else "red"
    table = Table(title="Verification", box=box.HEAVY, title_style=f"bold {color}")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")
    for key in [
        "verdict",
        "ljung_box_passed",
        "ljung_box_pvalue",
        "mase_sanity",
        "smape_range",
        "reason",
        "hint",
    ]:
        table.add_row(key, str(result.get(key)))
    console.print(table)


def print_final_result(winner: str, mase: float, smape: float, hardware_note: str, code: str) -> None:
    """Print final winner and reproducible code snippet."""
    summary = (
        f"Winner: {winner}\n"
        f"MASE: {mase:.4f}\n"
        f"sMAPE: {smape:.2f}%\n"
        f"Hardware Note: {hardware_note}"
    )
    console.print(Panel(summary, title="Final Result", border_style="green", box=box.DOUBLE))
    console.print(Panel(code, title="Reproducible sktime Code", border_style="cyan", box=box.ROUNDED))


def print_correction(hint: str, round: int) -> None:
    """Print correction/refinement round details."""
    body = Text.assemble((f"Refinement Round {round}", "bold yellow"), "\n", (hint, "white"))
    console.print(Panel(body, title="Correction", border_style="yellow", box=box.ROUNDED))

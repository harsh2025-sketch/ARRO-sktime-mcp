"""Terminal chat demo for ARRO conversational agent."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from agent.chat_agent import ChatAgent
from utils.ascii_art import print_banner


def main() -> None:
    """Run interactive terminal chat for ARRO."""
    console = Console()
    agent = ChatAgent()

    console.clear()
    print_banner()

    header = (
        "ARRO - Chat Agent\n"
        "Type your forecasting goal below\n"
        "Type 'exit' to quit"
    )
    console.print(Panel(header, border_style="cyan", title="ARRO"))

    while True:
        user_input = console.input("[bold cyan]You:[/bold cyan] ").strip()
        if user_input.lower() in {"exit", "quit"}:
            console.print("[bold green]ARRO:[/bold green] Session ended.")
            break

        reply = agent.chat(user_input)
        console.print(f"[bold green]ARRO:[/bold green] {reply.text}")

        if reply.result and not reply.result.get("error"):
            winner = reply.result.get("winner")
            mase = reply.result.get("mase")
            smape = reply.result.get("smape_pct")
            tier = reply.result.get("tier")
            console.print(
                Panel(
                    f"Winner: {winner}\nMASE: {mase:.4f}\nsMAPE: {smape:.2f}%\nTier: {tier}",
                    title="Result",
                    border_style="green",
                )
            )


if __name__ == "__main__":
    main()

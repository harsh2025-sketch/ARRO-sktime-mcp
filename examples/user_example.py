"""User-Centric Example: Simple Retail Sales Forecasting

This example shows how a non-technical user would interact with ARRO
to make a real-world business forecast.

Scenario: A retail manager wants to forecast sales for the next 6 months
to plan inventory and staffing.

User Skills: Minimal Python knowledge, familiar with spreadsheets/CSV files

Usage:
    python examples/user_example.py

Steps:
    1. Load their sales data (CSV or built-in)
    2. Ask ARRO to forecast
    3. View results and explanation
    4. Export forecast for business planning
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.loop import run_arro
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


def main():
    """Simple user-centric forecast workflow."""
    
    console.clear()
    
    # Welcome screen
    console.print(Panel(
        Text("📊 ARRO: Sales Forecasting Assistant\n\n"
             "I'll help you forecast your sales for better planning.",
             style="bold cyan"),
        border_style="cyan",
        title="Welcome"
    ))
    
    # Step 1: Ask what data to use
    console.print("\n[bold]Step 1: Select Your Data[/bold]")
    console.print("  1. Use example retail sales data (recommended for first-time users)")
    console.print("  2. Use airline passenger data (for learning)")
    console.print("  3. Upload your own CSV file (advanced)")
    
    choice = console.input("\nYour choice (1-3): ").strip()
    
    if choice == "3":
        csv_path = console.input("Enter path to your CSV file: ").strip()
        dataset = csv_path
        data_source = f"Your CSV: {csv_path}"
    elif choice == "2":
        dataset = "airline"
        data_source = "Public airline passenger data (1949-1960)"
    else:
        dataset = "retail_sales"
        data_source = "Example retail sales data (2022-2024)"
    
    console.print(f"\n✅ Using: {data_source}")
    
    # Step 2: Ask forecast horizon
    console.print("\n[bold]Step 2: How Far Ahead?[/bold]")
    console.print("  Common choices:")
    console.print("  • 3 months: short-term tactical planning")
    console.print("  • 6 months: medium-term planning")
    console.print("  • 12 months: annual business planning")
    
    horizon_input = console.input("\nForecast how many months ahead? (default 6): ").strip()
    horizon = int(horizon_input) if horizon_input.isdigit() else 6
    console.print(f"✅ Will forecast {horizon} months ahead")
    
    # Step 3: Run ARRO
    console.print("\n[bold]Step 3: ARRO is Analyzing Your Data[/bold]")
    console.print("This will take 10-30 seconds...\n")
    
    try:
        with console.status("[bold cyan]Analyzing data, evaluating models, verifying results...", spinner="dots"):
            result = run_arro(
                dataset_name=dataset,
                horizon=int(horizon),
                user_goal=f"Forecast {data_source} for business planning",
                verbose=False
            )
    except Exception as e:
        console.print(f"\n[red]❌ Error: {str(e)[:200]}[/red]")
        return
    
    if result.get("error"):
        console.print(f"\n[red]❌ Forecasting failed: {result['error']}[/red]")
        return
    
    # Step 4: Show results in plain English
    console.print("\n" + "=" * 70)
    console.print("[bold]📈 YOUR FORECAST[/bold]")
    console.print("=" * 70)
    
    winner = result.get("winner")
    mase = result.get("mase")
    smape = result.get("smape_pct")
    hardware = result.get("hardware", {})
    metadata = result.get("metadata", {})
    seasonality = result.get("seasonality", {})
    verification = result.get("verification", {})
    
    # Executive summary
    summary_table = Table(title="Executive Summary", border_style="green")
    summary_table.add_column("Metric", style="bold cyan")
    summary_table.add_column("Value", style="white")
    
    summary_table.add_row("Best Model", winner)
    summary_table.add_row("Average Error", f"{float(smape):.1f}%")
    summary_table.add_row("Error Type", f"MASE = {float(mase):.2f}")
    summary_table.add_row("Quality Check", "✅ PASS" if verification.get("verdict") == "PASS" else "⚠️  CAUTION")
    summary_table.add_row("Forecast Length", f"{horizon} months")
    
    console.print(summary_table)
    
    # What does this mean?
    console.print("\n[bold cyan]What Does This Mean?[/bold cyan]")
    
    if float(smape) < 5:
        accuracy_level = "excellent (very reliable)"
    elif float(smape) < 15:
        accuracy_level = "good (quite reliable)"
    elif float(smape) < 30:
        accuracy_level = "fair (reasonable guide)"
    else:
        accuracy_level = "limited (use with caution)"
    
    console.print(f"""
Your forecast has {accuracy_level} accuracy. This means:

• ARRO tested {result.get('metadata', {}).get('length', '?')} historical observations
• Selected {winner} as the best model
• On average, predictions will be off by {float(smape):.1f}%
• Model was verified with statistical tests
""")
    
    # Data insights
    console.print("[bold cyan]📊 About Your Data[/bold cyan]")
    
    trend = metadata.get("trend", "flat")
    has_seasonality = seasonality.get("is_seasonal", False)
    
    insights = [
        f"• Historical trend: {trend.upper()}",
    ]
    
    if has_seasonality:
        period = seasonality.get("period", "?")
        insights.append(f"• Pattern repeats every {period} periods (seasonal)")
    else:
        insights.append("• No repeating seasonal pattern detected")
    
    insights.append(f"• Your device: {hardware.get('recommended_tier', 'lightweight').upper()} tier")
    
    for insight in insights:
        console.print(insight)
    
    # Key warning if needed
    if verification.get("verdict") != "PASS":
        console.print("\n[bold yellow]⚠️  Verification Note[/bold yellow]")
        console.print(f"Reason: {verification.get('reason', 'Data characteristics were challenging')}")
        console.print("→ Use forecast as a guide, not as exact predictions")
    
    # Step 5: Export results
    console.print("\n[bold]Step 4: What Next?[/bold]")
    
    export_table = Table(border_style="blue")
    export_table.add_column("Option", style="bold cyan")
    export_table.add_column("Action", style="white")
    
    export_table.add_row("📋 Copy Forecast", "Forecast values are ready to export")
    export_table.add_row("🐍 Use Code", "Python code is ready to copy/run")
    export_table.add_row("💬 Ask Questions", "Run: python chat_demo.py")
    export_table.add_row("🌐 Web Interface", "Run: streamlit run app.py")
    
    console.print(export_table)
    
    # Show the Python code
    if console.input("\n📋 Show me the Python code I can use? (y/n): ").strip().lower() == "y":
        console.print("\n[bold cyan]Python Code to Reproduce This Forecast:[/bold cyan]")
        console.print(Panel(result.get("sktime_code", "# Code unavailable"), border_style="cyan"))
    
    # Final message
    console.print("\n" + "=" * 70)
    console.print(Panel(
        "[bold green]✅ Forecast Complete![/bold green]\n\n"
        f"Your {horizon}-month forecast is ready to use.\n"
        f"Expected accuracy: {float(smape):.1f}%\n\n"
        "Questions? Try: python chat_demo.py",
        border_style="green",
        title="Summary"
    ))


if __name__ == "__main__":
    main()

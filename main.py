#!/usr/bin/env python3
"""株価監視・売買アドバイスエージェント"""

import os
import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from stock_data import fetch_price_history, fetch_fundamentals, get_current_price, normalize_ticker
from technical_analysis import compute_indicators, summarize_signals
from advisor import get_ai_advice
from portfolio import evaluate_portfolio

load_dotenv()
console = Console()


def check_api_key():
    if not os.getenv("GEMINI_API_KEY"):
        console.print("[bold red]エラー:[/] GEMINI_API_KEY が設定されていません。")
        console.print(".env ファイルに GEMINI_API_KEY=your_key を追加してください。")
        sys.exit(1)


def print_banner():
    console.print(Panel.fit(
        "[bold cyan]株価監視・売買アドバイスエージェント[/]\n"
        "[dim]日本株・米国株対応 | テクニカル + ファンダメンタル + AI分析[/]",
        border_style="cyan",
    ))


def _pl_markup(value, suffix=""):
    """損益値を色付きマークアップに（プラス緑・マイナス赤）"""
    if value is None:
        return "N/A"
    color = "green" if value >= 0 else "red"
    sign = "+" if value >= 0 else ""
    return f"[{color}]{sign}{value:,.2f}{suffix}[/]"


def print_portfolio(portfolio: dict):
    """保有株・監視リストのダッシュボードを表示"""
    holdings = portfolio["holdings"]
    watchlist = portfolio["watchlist"]

    # 保有株テーブル
    if holdings:
        table = Table(title="📊 保有株", box=box.ROUNDED, border_style="cyan")
        table.add_column("コード", style="bold")
        table.add_column("銘柄名")
        table.add_column("株数", justify="right")
        table.add_column("取得単価", justify="right")
        table.add_column("現在値", justify="right")
        table.add_column("評価額", justify="right")
        table.add_column("評価損益", justify="right")
        table.add_column("損益率", justify="right")
        table.add_column("保有期間", justify="right")
        table.add_column("アラート")

        for h in holdings:
            cur = h.get("currency", "")
            alert = h.get("alert", "")
            # 売りシグナルがあれば赤、それ以外は黄
            alert_color = "bold red" if h.get("sell_signal") else "yellow"
            table.add_row(
                h["ticker"],
                h.get("name") or "-",
                f"{h['shares']:,.0f}" if h.get("shares") else "-",
                f"{h['avg_cost']:,.2f}" if h.get("avg_cost") else "-",
                f"{h['current_price']:,.2f}" if h.get("current_price") else "N/A",
                f"{h['market_value']:,.0f} {cur}" if h.get("market_value") else "-",
                _pl_markup(h.get("pl"), f" {cur}"),
                _pl_markup(h.get("pl_pct"), "%"),
                h.get("holding_period") or "-",
                f"[{alert_color}]{alert}[/]" if alert else "",
            )
        console.print(table)

        # 売り検討サマリー
        sell_targets = [h for h in holdings if h.get("sell_signal")]
        if sell_targets:
            console.print("\n[bold red]📉 売り検討シグナル:[/]")
            for h in sell_targets:
                reasons = " / ".join(h.get("sell_reasons", []))
                console.print(f"  • {h['ticker']} {h.get('name','')}：{reasons}")

        # 通貨別合計
        for cur, b in portfolio["totals"].items():
            console.print(
                f"  [bold]{cur} 合計:[/] 評価額 {b['value']:,.0f} / "
                f"取得 {b['cost']:,.0f} / "
                f"損益 {_pl_markup(b.get('pl'))} ({_pl_markup(b.get('pl_pct'), '%')})"
            )

    # 監視リストテーブル
    if watchlist:
        table = Table(title="👀 監視リスト", box=box.ROUNDED, border_style="magenta")
        table.add_column("銘柄", style="bold")
        table.add_column("現在値", justify="right")
        table.add_column("買い目標", justify="right")
        table.add_column("アラート")
        table.add_column("メモ", style="dim")

        for w in watchlist:
            table.add_row(
                w["ticker"],
                f"{w['current_price']:,.2f}" if w.get("current_price") else "N/A",
                f"{w['target_buy']:,.2f}" if w.get("target_buy") else "-",
                f"[yellow]{w['alert']}[/]" if w.get("alert") else "",
                w.get("memo", ""),
            )
        console.print(table)

    if not holdings and not watchlist:
        console.print("[dim]holdings.csv / watchlist.csv に銘柄が登録されていません。[/]")


def print_technical_summary(summary: dict):
    table = Table(title="テクニカル指標", box=box.ROUNDED, border_style="blue")
    table.add_column("指標", style="bold")
    table.add_column("値", justify="right")

    def fmt(v, decimals=2):
        return f"{v:,.{decimals}f}" if v is not None else "N/A"

    rsi = summary.get("RSI")
    table.add_row("現在株価", f"[bold yellow]{fmt(summary.get('現在株価'))}[/]")
    table.add_row("MA5", fmt(summary.get("MA5")))
    table.add_row("MA25", fmt(summary.get("MA25")))
    table.add_row("MA75", fmt(summary.get("MA75")))

    rsi_color = "green" if rsi and rsi < 30 else "red" if rsi and rsi > 70 else "white"
    table.add_row("RSI (14)", f"[{rsi_color}]{fmt(rsi, 1)}[/]")
    table.add_row("MACD", fmt(summary.get("MACD"), 4))
    table.add_row("BB上限", fmt(summary.get("BB上限")))
    table.add_row("BB下限", fmt(summary.get("BB下限")))

    console.print(table)

    signals = summary.get("シグナル", [])
    if signals:
        console.print("\n[bold magenta]検出シグナル:[/]")
        for s in signals:
            icon = "🔼" if "買い" in s else "🔽" if "売り" in s else "⚠️"
            console.print(f"  {icon} {s}")


def print_fundamentals(fundamentals: dict):
    table = Table(title="ファンダメンタル指標", box=box.ROUNDED, border_style="green")
    table.add_column("項目", style="bold")
    table.add_column("値", justify="right")
    for k, v in fundamentals.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:,.2f}")
        elif isinstance(v, int):
            table.add_row(k, f"{v:,}")
        else:
            table.add_row(k, str(v))
    console.print(table)


def analyze_stock(ticker: str) -> tuple[dict, dict]:
    """株価データを取得・分析してサマリーを返す"""
    console.print(f"\n[dim]データ取得中: {normalize_ticker(ticker)}...[/]")

    df = fetch_price_history(ticker)
    df = compute_indicators(df)
    current_price = get_current_price(ticker)
    technical = summarize_signals(df, current_price)
    fundamentals = fetch_fundamentals(ticker)

    return technical, fundamentals


def analyze_and_advise(ticker: str):
    """1銘柄を詳細分析し、AIアドバイス＋対話ループへ"""
    try:
        technical, fundamentals = analyze_stock(ticker)
    except ValueError as e:
        console.print(f"[red]エラー: {e}[/]")
        return

    console.print()
    print_technical_summary(technical)
    console.print()
    print_fundamentals(fundamentals)

    console.print("\n[dim]AI分析を生成中...[/]")
    advice, history = get_ai_advice(ticker, technical, fundamentals, [])
    console.print(Panel(
        advice,
        title=f"[bold green]AI投資アドバイス（{ticker}）[/]",
        border_style="green",
        padding=(1, 2),
    ))

    console.print("\n[dim]追加で質問があればどうぞ。'back' で一覧へ戻る[/]")
    while True:
        user_input = console.input("\n[bold cyan]質問 > [/]").strip()
        if not user_input:
            continue
        if user_input.lower() in ("back", "exit"):
            break

        history.append({"role": "user", "parts": [user_input]})
        console.print("\n[dim]回答生成中...[/]")
        answer, history = get_ai_advice(ticker, technical, fundamentals, history)
        console.print(Panel(
            answer,
            title="[bold green]アドバイザー[/]",
            border_style="green",
            padding=(1, 2),
        ))


def run_agent():
    check_api_key()
    print_banner()

    console.print("\n[dim]ポートフォリオを評価中...[/]\n")
    portfolio = evaluate_portfolio()
    print_portfolio(portfolio)

    console.print(
        "\n[bold]銘柄を入力すると詳細分析します[/] "
        "[dim](例: 7203, AAPL / 'r' で再評価 / 'exit' で終了)[/]"
    )

    while True:
        cmd = console.input("\n[bold cyan]ティッカー > [/]").strip()
        if not cmd:
            continue
        if cmd.lower() == "exit":
            break
        if cmd.lower() == "r":
            console.print("\n[dim]ポートフォリオを再評価中...[/]\n")
            portfolio = evaluate_portfolio()
            print_portfolio(portfolio)
            continue

        analyze_and_advise(cmd)
        console.print("\n[dim]── 一覧に戻りました。次の銘柄を入力してください ──[/]")

    console.print("\n[cyan]ご利用ありがとうございました。[/]")


if __name__ == "__main__":
    run_agent()

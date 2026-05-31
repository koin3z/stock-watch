import csv
import os
from datetime import datetime

from stock_data import get_current_price, normalize_ticker, resolve_name, fetch_price_history
from technical_analysis import compute_indicators, check_sell_signals

HOLDINGS_FILE = "holdings.csv"
WATCHLIST_FILE = "watchlist.csv"

HOLDINGS_COLUMNS = ["ticker", "shares", "avg_cost", "buy_date", "target_price", "stop_loss", "memo"]
WATCHLIST_COLUMNS = ["ticker", "target_buy", "memo"]


def _parse_float(value):
    """空文字や None を安全に float へ変換（変換不可なら None）"""
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_holdings(path: str = HOLDINGS_FILE) -> list[dict]:
    """保有株CSVを読み込む"""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not (row.get("ticker") or "").strip():
                continue
            rows.append({
                "ticker": row["ticker"].strip(),
                "shares": _parse_float(row.get("shares")) or 0,
                "avg_cost": _parse_float(row.get("avg_cost")),
                "buy_date": (row.get("buy_date") or "").strip() or None,
                "target_price": _parse_float(row.get("target_price")),
                "stop_loss": _parse_float(row.get("stop_loss")),
                "memo": (row.get("memo") or "").strip(),
            })
    return rows


def load_watchlist(path: str = WATCHLIST_FILE) -> list[dict]:
    """監視リストCSVを読み込む"""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not (row.get("ticker") or "").strip():
                continue
            rows.append({
                "ticker": row["ticker"].strip(),
                "target_buy": _parse_float(row.get("target_buy")),
                "memo": (row.get("memo") or "").strip(),
            })
    return rows


def _currency_of(ticker: str) -> str:
    """ティッカーから通貨を推定（.T 等の日本株は円、それ以外はドル）"""
    norm = normalize_ticker(ticker)
    return "JPY" if norm.endswith(".T") else "USD"


def _holding_period(buy_date: str | None) -> str | None:
    """取得日から保有期間を計算"""
    if not buy_date:
        return None
    try:
        bought = datetime.strptime(buy_date, "%Y-%m-%d")
    except ValueError:
        return None
    days = (datetime.now() - bought).days
    if days < 0:
        return None
    years, rem = divmod(days, 365)
    months = rem // 30
    parts = []
    if years:
        parts.append(f"{years}年")
    if months:
        parts.append(f"{months}ヶ月")
    if not parts:
        parts.append(f"{days}日")
    return "".join(parts)


def _load_name_map() -> dict[str, str]:
    """全ユニバースを統合した銘柄名辞書を遅延読み込み"""
    from universes import load_all_names
    return load_all_names()


def evaluate_holding(holding: dict, name_map: dict[str, str] | None = None) -> dict:
    """保有株の現在価格・評価損益・各種判定を計算"""
    ticker = holding["ticker"]
    result = dict(holding)
    result["name"] = resolve_name(ticker, name_map)
    result["currency"] = _currency_of(ticker)
    result["holding_period"] = _holding_period(holding.get("buy_date"))
    result["sell_signal"] = False
    result["sell_reasons"] = []

    # 株価履歴を取得し、現在値（直近終値）とテクニカル売りシグナルを判定
    try:
        df = compute_indicators(fetch_price_history(ticker))
        price = float(df["Close"].iloc[-1])
    except ValueError:
        result["current_price"] = None
        result["market_value"] = None
        result["pl"] = None
        result["pl_pct"] = None
        result["alert"] = "価格取得失敗"
        return result

    shares = holding["shares"]
    avg_cost = holding["avg_cost"]
    result["current_price"] = price
    result["market_value"] = price * shares if shares else None

    if avg_cost and shares:
        cost_total = avg_cost * shares
        pl = price * shares - cost_total
        result["pl"] = pl
        result["pl_pct"] = (pl / cost_total) * 100 if cost_total else None
    else:
        result["pl"] = None
        result["pl_pct"] = None

    # 売り検討シグナル（MACDデッドクロス / 一目・転換線下抜け）
    sell_reasons = check_sell_signals(df)
    result["sell_signal"] = bool(sell_reasons)
    result["sell_reasons"] = sell_reasons

    # アラート（利確・損切り・売りシグナル）
    alerts = []
    if holding.get("target_price") and price >= holding["target_price"]:
        alerts.append(f"🎯 目標株価{holding['target_price']:,.0f}到達（利確検討）")
    if holding.get("stop_loss") and price <= holding["stop_loss"]:
        alerts.append(f"🛑 損切りライン{holding['stop_loss']:,.0f}到達（撤退検討）")
    if sell_reasons:
        alerts.append("📉 売り検討（" + " / ".join(sell_reasons) + "）")
    result["alert"] = " / ".join(alerts) if alerts else ""
    return result


def evaluate_watch(item: dict, name_map: dict[str, str] | None = None) -> dict:
    """監視銘柄の現在価格・買い目標との乖離を計算"""
    ticker = item["ticker"]
    result = dict(item)
    result["name"] = resolve_name(ticker, name_map)
    try:
        price = get_current_price(ticker)
    except ValueError:
        result["current_price"] = None
        result["alert"] = "価格取得失敗"
        return result

    result["current_price"] = price
    target = item.get("target_buy")
    if target and price <= target:
        result["alert"] = f"📥 買い目標{target:,.0f}以下（仕込み検討）"
    else:
        result["alert"] = ""
    return result


def evaluate_portfolio() -> dict:
    """保有株・監視リストをまとめて評価"""
    name_map = _load_name_map()
    holdings = [evaluate_holding(h, name_map) for h in load_holdings()]
    watchlist = [evaluate_watch(w, name_map) for w in load_watchlist()]

    # 通貨ごとに合計を集計（円とドルを混ぜない）
    totals: dict[str, dict] = {}
    for h in holdings:
        cur = h.get("currency", "USD")
        bucket = totals.setdefault(cur, {"value": 0.0, "cost": 0.0})
        if h.get("market_value"):
            bucket["value"] += h["market_value"]
        if h.get("avg_cost") and h.get("shares"):
            bucket["cost"] += h["avg_cost"] * h["shares"]

    for cur, b in totals.items():
        b["pl"] = b["value"] - b["cost"] if b["cost"] else None
        b["pl_pct"] = (b["pl"] / b["cost"] * 100) if b["cost"] else None

    return {
        "holdings": holdings,
        "watchlist": watchlist,
        "totals": totals,
    }


def _clean_value(value):
    """整数値の float（100.0）は 100 として書き出す。NaN/None は空文字に"""
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        if value.is_integer():
            return int(value)
    return value


def _write_csv(path: str, columns: list[str], rows: list[dict]):
    """指定カラムで CSV を書き出す（余分なキーは無視）"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            if (str(row.get("ticker") or "")).strip():
                writer.writerow({c: _clean_value(row.get(c)) for c in columns})


def save_holdings(rows: list[dict], path: str = HOLDINGS_FILE):
    """保有株を CSV に保存"""
    _write_csv(path, HOLDINGS_COLUMNS, rows)


def save_watchlist(rows: list[dict], path: str = WATCHLIST_FILE):
    """監視リストを CSV に保存"""
    _write_csv(path, WATCHLIST_COLUMNS, rows)

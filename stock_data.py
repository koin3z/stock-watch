import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def normalize_ticker(ticker: str) -> str:
    """日本株のティッカーを yfinance 形式に変換（例: 7203 → 7203.T）"""
    ticker = ticker.strip().upper()
    if ticker.isdigit() and len(ticker) == 4:
        return f"{ticker}.T"
    return ticker


def fetch_price_history(ticker: str, period_days: int = 180) -> pd.DataFrame:
    """株価履歴を取得"""
    normalized = normalize_ticker(ticker)
    end = datetime.now()
    start = end - timedelta(days=period_days)
    df = yf.download(normalized, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"株価データを取得できませんでした: {ticker} ({normalized})")
    # yfinance が MultiIndex カラムを返す場合はフラット化
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    return df


def fetch_fundamentals(ticker: str) -> dict:
    """ファンダメンタルデータを取得"""
    normalized = normalize_ticker(ticker)
    info = yf.Ticker(normalized).info

    fields = {
        "会社名": info.get("longName") or info.get("shortName", "N/A"),
        "セクター": info.get("sector", "N/A"),
        "業種": info.get("industry", "N/A"),
        "通貨": info.get("currency", "N/A"),
        "時価総額": info.get("marketCap"),
        "PER (TTM)": info.get("trailingPE"),
        "PER (予想)": info.get("forwardPE"),
        "PBR": info.get("priceToBook"),
        "EPS (TTM)": info.get("trailingEps"),
        "配当利回り": info.get("dividendYield"),
        "ROE": info.get("returnOnEquity"),
        "売上高成長率 (YoY)": info.get("revenueGrowth"),
        "利益率": info.get("profitMargins"),
        "自己資本比率": info.get("debtToEquity"),
        "52週高値": info.get("fiftyTwoWeekHigh"),
        "52週安値": info.get("fiftyTwoWeekLow"),
        "アナリスト目標株価": info.get("targetMeanPrice"),
        "アナリスト推奨": info.get("recommendationKey"),
    }

    # パーセント表示に変換
    for key in ["配当利回り", "ROE", "売上高成長率 (YoY)", "利益率"]:
        if fields[key] is not None:
            fields[key] = f"{fields[key] * 100:.2f}%"

    return {k: v for k, v in fields.items() if v is not None}


def get_current_price(ticker: str) -> float:
    """現在株価を取得"""
    normalized = normalize_ticker(ticker)
    ticker_obj = yf.Ticker(normalized)
    hist = ticker_obj.history(period="1d")
    if hist.empty:
        raise ValueError(f"現在株価を取得できませんでした: {ticker}")
    return float(hist["Close"].iloc[-1])


_NAME_CACHE: dict[str, str] = {}


def fetch_name(ticker: str) -> str:
    """銘柄名を取得（yfinance）。取得失敗時は空文字。簡易キャッシュ付き"""
    if ticker in _NAME_CACHE:
        return _NAME_CACHE[ticker]
    normalized = normalize_ticker(ticker)
    try:
        info = yf.Ticker(normalized).info
        name = info.get("longName") or info.get("shortName") or ""
    except Exception:
        name = ""
    _NAME_CACHE[ticker] = name
    return name


def resolve_name(ticker: str, name_map: dict[str, str] | None = None) -> str:
    """まずローカルの銘柄名辞書（日経225等）を参照し、無ければ yfinance で取得"""
    if name_map:
        key = ticker.strip()
        if key in name_map and name_map[key]:
            return name_map[key]
    return fetch_name(ticker)

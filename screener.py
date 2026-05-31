from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from stock_data import normalize_ticker
from technical_analysis import compute_indicators, detect_macd_cross, detect_kijun_cross
from universes import load_universe  # 後方互換のため再エクスポート


# 旧 API 互換: load_nikkei225() を残す
def load_nikkei225(path: str = "nikkei225.csv") -> dict[str, str]:
    return load_universe(path)


def _download_chunks(norm_map: dict[str, str], period_days: int,
                     chunk_size: int = 100, progress_callback=None) -> dict[str, pd.DataFrame]:
    end = datetime.now()
    start = end - timedelta(days=period_days)
    norms = list(norm_map.keys())
    result = {}

    for c in range(0, len(norms), chunk_size):
        chunk = norms[c:c + chunk_size]
        try:
            data = yf.download(
                chunk, start=start, end=end,
                progress=False, auto_adjust=True, group_by="ticker", threads=True,
            )
        except Exception:
            continue

        for norm in chunk:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    sub = data[norm].dropna(how="all")
                else:  # 単一銘柄
                    sub = data.dropna(how="all")
            except KeyError:
                continue
            if not sub.empty and len(sub) >= 60:
                result[norm_map[norm]] = sub

        if progress_callback:
            progress_callback(min(c + chunk_size, len(norms)), len(norms))
    return result


def screen(tickers: list[str], names: dict[str, str] | None = None,
           progress_callback=None) -> list[dict]:
    """各銘柄のMACDクロスと一目・基準線クロスを判定して返す。

    返り値の各要素: ticker, name, price, macd（golden/dead/None）,
    kijun（cross_above/cross_below/above/below/None）, bull_score（買い点灯数）
    """
    names = names or {}
    norm_map = {normalize_ticker(t): t for t in tickers}
    # ダウンロード進捗（0〜50%相当）はコールバックへ委譲
    frames = _download_chunks(norm_map, 220, progress_callback=progress_callback)
    results = []

    for ticker, df in frames.items():
        try:
            df = compute_indicators(df.copy())
        except Exception:
            continue

        macd = detect_macd_cross(df)
        kijun = detect_kijun_cross(df)
        price = float(df["Close"].iloc[-1])

        bull_score = 0
        if macd == "golden":
            bull_score += 1
        if kijun == "cross_above":
            bull_score += 1

        bear_score = 0
        if macd == "dead":
            bear_score += 1
        if kijun == "cross_below":
            bear_score += 1

        results.append({
            "ticker": ticker,
            "name": names.get(ticker, ""),
            "price": price,
            "macd": macd,
            "kijun": kijun,
            "bull_score": bull_score,
            "bear_score": bear_score,
        })

    # 買いシグナル点灯数→売りシグナル数の昇順 で並べ替え（強い買いを上位に）
    results.sort(key=lambda r: (-r["bull_score"], r["bear_score"], r["ticker"]))
    return results


MACD_LABEL = {"golden": "ゴールデンクロス", "dead": "デッドクロス"}
KIJUN_LABEL = {
    "cross_above": "基準線・上抜け", "cross_below": "基準線・下抜け",
    "above": "基準線より上", "below": "基準線より下",
}

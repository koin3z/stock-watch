import pandas as pd
import numpy as np


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """テクニカル指標を計算して df に追加"""
    close = df["Close"]

    # 移動平均
    df["MA5"] = close.rolling(5).mean()
    df["MA25"] = close.rolling(25).mean()
    df["MA75"] = close.rolling(75).mean()

    # RSI (14日)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # ボリンジャーバンド (20日, 2σ)
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_upper"] = ma20 + 2 * std20
    df["BB_lower"] = ma20 - 2 * std20
    df["BB_mid"] = ma20

    # 一目均衡表
    high = df["High"]
    low = df["Low"]
    # 転換線（9日）
    df["ICH_tenkan"] = (high.rolling(9).max() + low.rolling(9).min()) / 2
    # 基準線（26日）
    df["ICH_kijun"] = (high.rolling(26).max() + low.rolling(26).min()) / 2
    # 先行スパンA・B（雲）
    df["ICH_spanA"] = ((df["ICH_tenkan"] + df["ICH_kijun"]) / 2).shift(26)
    df["ICH_spanB"] = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

    return df


def _val(row, col):
    """行から欠損安全に float を取り出す"""
    v = row[col]
    return None if pd.isna(v) else float(v)


def detect_macd_cross(df: pd.DataFrame) -> str | None:
    """直近のMACDクロスを判定: 'golden'（ゴールデン）/ 'dead'（デッド）/ None"""
    if len(df) < 2:
        return None
    latest, prev = df.iloc[-1], df.iloc[-2]
    macd, sig = _val(latest, "MACD"), _val(latest, "MACD_signal")
    pmacd, psig = _val(prev, "MACD"), _val(prev, "MACD_signal")
    if None in (macd, sig, pmacd, psig):
        return None
    if pmacd <= psig and macd > sig:
        return "golden"
    if pmacd >= psig and macd < sig:
        return "dead"
    return None


def detect_kijun_cross(df: pd.DataFrame) -> str | None:
    """株価と一目均衡表・基準線の関係を判定:
    'cross_above'（当日上抜け）/ 'cross_below'（当日下抜け）/
    'above'（基準線より上）/ 'below'（基準線より下）/ None"""
    if len(df) < 2:
        return None
    latest, prev = df.iloc[-1], df.iloc[-2]
    close, kijun = _val(latest, "Close"), _val(latest, "ICH_kijun")
    pclose, pkijun = _val(prev, "Close"), _val(prev, "ICH_kijun")
    if None in (close, kijun):
        return None
    if None not in (pclose, pkijun):
        if pclose <= pkijun and close > kijun:
            return "cross_above"
        if pclose >= pkijun and close < kijun:
            return "cross_below"
    return "above" if close > kijun else "below"


def detect_tenkan_cross(df: pd.DataFrame) -> str | None:
    """株価と一目均衡表・転換線（9日）の関係を判定:
    'cross_above'（当日上抜け）/ 'cross_below'（当日下抜け）/
    'above'（転換線より上）/ 'below'（転換線より下）/ None"""
    if len(df) < 2:
        return None
    latest, prev = df.iloc[-1], df.iloc[-2]
    close, tenkan = _val(latest, "Close"), _val(latest, "ICH_tenkan")
    pclose, ptenkan = _val(prev, "Close"), _val(prev, "ICH_tenkan")
    if None in (close, tenkan):
        return None
    if None not in (pclose, ptenkan):
        if pclose <= ptenkan and close > tenkan:
            return "cross_above"
        if pclose >= ptenkan and close < tenkan:
            return "cross_below"
    return "above" if close > tenkan else "below"


def check_sell_signals(df: pd.DataFrame) -> list[str]:
    """保有株の売り検討シグナルを返す（該当する理由のリスト）。
    - MACD デッドクロス
    - 一目均衡表・転換線の下抜け"""
    reasons = []
    if detect_macd_cross(df) == "dead":
        reasons.append("MACDデッドクロス")
    if detect_tenkan_cross(df) == "cross_below":
        reasons.append("一目・転換線を下抜け")
    return reasons


def summarize_signals(df: pd.DataFrame, current_price: float) -> dict:
    """最新の指標値とシグナルをまとめる"""
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    close = float(latest["Close"])

    ma5 = float(latest["MA5"]) if not pd.isna(latest["MA5"]) else None
    ma25 = float(latest["MA25"]) if not pd.isna(latest["MA25"]) else None
    ma75 = float(latest["MA75"]) if not pd.isna(latest["MA75"]) else None
    rsi = float(latest["RSI"]) if not pd.isna(latest["RSI"]) else None
    macd = float(latest["MACD"]) if not pd.isna(latest["MACD"]) else None
    macd_sig = float(latest["MACD_signal"]) if not pd.isna(latest["MACD_signal"]) else None
    macd_hist = float(latest["MACD_hist"]) if not pd.isna(latest["MACD_hist"]) else None
    bb_upper = float(latest["BB_upper"]) if not pd.isna(latest["BB_upper"]) else None
    bb_lower = float(latest["BB_lower"]) if not pd.isna(latest["BB_lower"]) else None
    bb_mid = float(latest["BB_mid"]) if not pd.isna(latest["BB_mid"]) else None

    signals = []

    # ゴールデンクロス / デッドクロス
    if ma5 and ma25:
        prev_ma5 = float(prev["MA5"]) if not pd.isna(prev["MA5"]) else None
        prev_ma25 = float(prev["MA25"]) if not pd.isna(prev["MA25"]) else None
        if prev_ma5 and prev_ma25:
            if prev_ma5 < prev_ma25 and ma5 > ma25:
                signals.append("ゴールデンクロス発生（MA5がMA25を上抜け）→ 買いシグナル")
            elif prev_ma5 > prev_ma25 and ma5 < ma25:
                signals.append("デッドクロス発生（MA5がMA25を下抜け）→ 売りシグナル")

    # RSIシグナル
    if rsi is not None:
        if rsi < 30:
            signals.append(f"RSI={rsi:.1f} → 売られすぎ圏（買い検討）")
        elif rsi > 70:
            signals.append(f"RSI={rsi:.1f} → 買われすぎ圏（売り検討）")

    # MACDシグナル
    macd_cross = detect_macd_cross(df)
    if macd_cross == "golden":
        signals.append("MACDがシグナルラインを上抜け（ゴールデンクロス）→ 買いシグナル")
    elif macd_cross == "dead":
        signals.append("MACDがシグナルラインを下抜け（デッドクロス）→ 売りシグナル")

    # 一目均衡表・基準線
    kijun = float(latest["ICH_kijun"]) if not pd.isna(latest["ICH_kijun"]) else None
    kijun_state = detect_kijun_cross(df)
    if kijun_state == "cross_above":
        signals.append("株価が一目・基準線を上抜け → 買いシグナル")
    elif kijun_state == "cross_below":
        signals.append("株価が一目・基準線を下抜け → 売りシグナル")

    # ボリンジャーバンド
    if bb_upper and bb_lower:
        if close > bb_upper:
            signals.append("株価がボリンジャーバンド上限を突破 → 過熱感あり")
        elif close < bb_lower:
            signals.append("株価がボリンジャーバンド下限を下回り → 売られすぎの可能性")

    return {
        "現在株価": close,
        "MA5": ma5,
        "MA25": ma25,
        "MA75": ma75,
        "RSI": rsi,
        "MACD": macd,
        "MACDシグナル": macd_sig,
        "MACDヒストグラム": macd_hist,
        "BB上限": bb_upper,
        "BB中心": bb_mid,
        "BB下限": bb_lower,
        "一目・基準線": kijun,
        "一目・基準線判定": {"above": "上", "below": "下", "cross_above": "上抜け", "cross_below": "下抜け"}.get(kijun_state),
        "シグナル": signals,
    }

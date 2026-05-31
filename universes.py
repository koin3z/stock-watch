"""スクリーニング対象ユニバース（銘柄リスト）の定義と読み込み。

各ユニバースは `ticker,name` 形式の CSV。
- nikkei225.csv     … 日経225（内蔵）
- topix.csv         … 東証プライム全銘柄 = TOPIX（build_universes.py で生成）
- tse_standard.csv  … 東証スタンダード（build_universes.py で生成）
"""

import csv
import os

# 表示順。key=内部キー / label=GUI表示名 / file=CSVパス
UNIVERSES = [
    {"key": "nikkei225", "label": "日経225", "file": "nikkei225.csv"},
    {"key": "topix", "label": "TOPIX（東証プライム全銘柄）", "file": "topix.csv"},
    {"key": "tse_standard", "label": "東証スタンダード市場", "file": "tse_standard.csv"},
]


def load_universe(path: str) -> dict[str, str]:
    """CSV から {ticker: 銘柄名} を読み込む"""
    mapping = {}
    if not os.path.exists(path):
        return mapping
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t = (row.get("ticker") or "").strip()
            if t:
                mapping[t] = (row.get("name") or "").strip()
    return mapping


def available_universes() -> list[dict]:
    """CSV が存在するユニバースのみ返す（銘柄数付き）"""
    result = []
    for u in UNIVERSES:
        if os.path.exists(u["file"]):
            count = len(load_universe(u["file"]))
            result.append({**u, "count": count})
    return result


def get_universe_by_label(label: str) -> dict | None:
    for u in UNIVERSES:
        if u["label"] == label:
            return u
    return None


def load_all_names() -> dict[str, str]:
    """全ユニバースを統合した銘柄名辞書（名前解決用）。
    後勝ちを避けるため、先に読んだ名前を優先する。"""
    merged: dict[str, str] = {}
    for u in UNIVERSES:
        for ticker, name in load_universe(u["file"]).items():
            if ticker not in merged and name:
                merged[ticker] = name
    return merged

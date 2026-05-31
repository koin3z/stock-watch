#!/usr/bin/env python3
"""JPX 公式の上場銘柄一覧から、スクリーニング対象ユニバースの CSV を生成する。

生成ファイル:
    topix.csv        … 東証プライム（内国株式）= TOPIX 構成銘柄
    tse_standard.csv … 東証スタンダード（内国株式）

使い方:
    uv run python build_universes.py
"""

import urllib.request

import pandas as pd

JPX_URL = (
    "https://www.jpx.co.jp/markets/statistics-equities/misc/"
    "tvdivq0000001vg2-att/data_j.xls"
)
LOCAL_XLS = "data_j.xls"

# 市場・商品区分 → 出力ファイル
SEGMENTS = {
    "プライム（内国株式）": "topix.csv",
    "スタンダード（内国株式）": "tse_standard.csv",
}


def download(path: str = LOCAL_XLS):
    req = urllib.request.Request(JPX_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    print(f"ダウンロード完了: {path} ({len(data):,} bytes)")


def build(xls_path: str = LOCAL_XLS):
    df = pd.read_excel(xls_path, dtype={"コード": str})
    df["コード"] = df["コード"].astype(str).str.strip()
    df["銘柄名"] = df["銘柄名"].astype(str).str.strip()

    for segment, out in SEGMENTS.items():
        sub = df[df["市場・商品区分"] == segment][["コード", "銘柄名"]].copy()
        sub = sub.rename(columns={"コード": "ticker", "銘柄名": "name"})
        sub = sub.sort_values("ticker")
        sub.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"生成: {out} … {len(sub)} 銘柄")


if __name__ == "__main__":
    download()
    build()

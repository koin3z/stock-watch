#!/usr/bin/env python3
"""株価監視・売買アドバイスエージェント — Streamlit GUI"""

import os

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv

from stock_data import fetch_price_history, fetch_fundamentals, get_current_price, normalize_ticker
from technical_analysis import compute_indicators, summarize_signals
from advisor import get_ai_advice
import portfolio
import screener
import universes

load_dotenv()

st.set_page_config(page_title="株価アドバイザー", page_icon="📈", layout="wide")


# ---------- データ取得（キャッシュ付き） ----------

@st.cache_data(ttl=300, show_spinner=False)
def load_portfolio():
    return portfolio.evaluate_portfolio()


@st.cache_data(ttl=300, show_spinner=False)
def load_stock_detail(ticker: str):
    df = fetch_price_history(ticker)
    df = compute_indicators(df)
    price = get_current_price(ticker)
    technical = summarize_signals(df, price)
    fundamentals = fetch_fundamentals(ticker)
    return df, technical, fundamentals


# ---------- チャート ----------

def build_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03,
        subplot_titles=(f"{ticker} 株価 + 移動平均 / ボリンジャーバンド", "RSI", "MACD"),
    )

    # ローソク足
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="株価", increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # 移動平均
    for col, color in [("MA5", "#ffa726"), ("MA25", "#42a5f5"), ("MA75", "#ab47bc")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                 line=dict(width=1, color=color)), row=1, col=1)

    # ボリンジャーバンド
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB上限",
                             line=dict(width=1, color="rgba(150,150,150,0.4)")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB下限",
                             line=dict(width=1, color="rgba(150,150,150,0.4)"),
                             fill="tonexty", fillcolor="rgba(150,150,150,0.08)"), row=1, col=1)

    # 一目均衡表：雲（先行スパンA・B）
    fig.add_trace(go.Scatter(x=df.index, y=df["ICH_spanA"], name="先行スパンA",
                             line=dict(width=0.5, color="rgba(38,166,154,0.3)")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ICH_spanB"], name="先行スパンB",
                             line=dict(width=0.5, color="rgba(239,83,80,0.3)"),
                             fill="tonexty", fillcolor="rgba(120,144,156,0.12)"), row=1, col=1)
    # 一目均衡表：基準線・転換線
    fig.add_trace(go.Scatter(x=df.index, y=df["ICH_kijun"], name="基準線",
                             line=dict(width=1.5, color="#d81b60")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ICH_tenkan"], name="転換線",
                             line=dict(width=1, color="#1e88e5", dash="dot")), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                             line=dict(width=1.2, color="#7e57c2")), row=2, col=1)
    fig.add_hline(y=70, line=dict(color="red", width=1, dash="dash"), row=2, col=1)
    fig.add_hline(y=30, line=dict(color="green", width=1, dash="dash"), row=2, col=1)

    # MACD
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                             line=dict(width=1.2, color="#29b6f6")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal",
                             line=dict(width=1.2, color="#ff7043")), row=3, col=1)
    colors = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Hist",
                         marker_color=colors), row=3, col=1)

    fig.update_layout(
        height=720, margin=dict(l=10, r=10, t=40, b=10),
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02, x=0),
        hovermode="x unified",
    )
    return fig


# ---------- 損益の色付け ----------

def color_pl(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return "color: #26a69a" if val >= 0 else "color: #ef5350"


# ---------- ダッシュボード ----------

def render_dashboard():
    st.subheader("📊 ポートフォリオ")

    if st.button("🔄 株価を再取得", help="キャッシュを破棄して最新値を取得"):
        st.cache_data.clear()
        st.rerun()

    pf = load_portfolio()
    holdings = pf["holdings"]
    watchlist = pf["watchlist"]

    # 通貨別サマリー
    if pf["totals"]:
        cols = st.columns(len(pf["totals"]))
        for col, (cur, b) in zip(cols, pf["totals"].items()):
            pl = b.get("pl")
            pl_pct = b.get("pl_pct")
            delta = f"{pl:+,.0f} {cur} ({pl_pct:+.1f}%)" if pl is not None else None
            col.metric(f"{cur} 評価額", f"{b['value']:,.0f}", delta)

    # 保有株テーブル
    if holdings:
        st.markdown("##### 保有株")

        # 売り検討フラグの立った銘柄を上部に明示
        sell_targets = [h for h in holdings if h.get("sell_signal")]
        if sell_targets:
            lines = "\n".join(
                f"- **{h['ticker']} {h.get('name','')}**："
                + " / ".join(h.get("sell_reasons", []))
                for h in sell_targets
            )
            st.warning(f"📉 **売り検討シグナルが点灯しています（{len(sell_targets)}件）**\n\n{lines}")

        df = pd.DataFrame([{
            "売り": "📉" if h.get("sell_signal") else "",
            "コード": h["ticker"],
            "銘柄名": h.get("name"),
            "株数": h.get("shares"),
            "取得単価": h.get("avg_cost"),
            "現在値": h.get("current_price"),
            "評価額": h.get("market_value"),
            "評価損益": h.get("pl"),
            "損益率%": h.get("pl_pct"),
            "保有期間": h.get("holding_period"),
            "通貨": h.get("currency"),
            "売りシグナル": " / ".join(h.get("sell_reasons", [])),
            "アラート": h.get("alert"),
        } for h in holdings])

        def highlight_sell(row):
            if row["売り"]:
                return ["background-color: rgba(239,83,80,0.12)"] * len(row)
            return [""] * len(row)

        styled = (df.style
                  .map(color_pl, subset=["評価損益", "損益率%"])
                  .apply(highlight_sell, axis=1)
                  .format({
                      "取得単価": "{:,.2f}", "現在値": "{:,.2f}", "評価額": "{:,.0f}",
                      "評価損益": "{:+,.0f}", "損益率%": "{:+.1f}", "株数": "{:,.0f}",
                  }, na_rep="-"))
        st.dataframe(styled, use_container_width=True, hide_index=True)

    # 監視リストテーブル
    if watchlist:
        st.markdown("##### 👀 監視リスト")
        df = pd.DataFrame([{
            "コード": w["ticker"],
            "銘柄名": w.get("name"),
            "現在値": w.get("current_price"),
            "買い目標": w.get("target_buy"),
            "アラート": w.get("alert"),
            "メモ": w.get("memo"),
        } for w in watchlist])
        st.dataframe(df.style.format({"現在値": "{:,.2f}", "買い目標": "{:,.2f}"}, na_rep="-"),
                     use_container_width=True, hide_index=True)

    if not holdings and not watchlist:
        st.info("holdings.csv / watchlist.csv に銘柄が登録されていません。「編集」タブから追加できます。")


# ---------- 詳細分析 ----------

def render_detail():
    st.subheader("🔍 個別分析")

    # 候補リスト（保有株＋監視銘柄）— コードと銘柄名を併記
    pf = load_portfolio()
    label_to_ticker = {}
    for item in pf["holdings"] + pf["watchlist"]:
        t = item["ticker"]
        if t in label_to_ticker.values():
            continue
        name = item.get("name") or ""
        label_to_ticker[f"{t}　{name}".rstrip()] = t

    col1, col2 = st.columns([2, 1])
    with col1:
        manual = st.text_input("ティッカーを入力", placeholder="例: 7203, AAPL, NVDA")
    with col2:
        picked_label = st.selectbox("または保有・監視銘柄から選択", [""] + list(label_to_ticker))

    ticker = manual.strip() or label_to_ticker.get(picked_label, "")
    if not ticker:
        st.info("ティッカーを入力するか、一覧から選択してください。")
        return

    try:
        with st.spinner(f"{normalize_ticker(ticker)} のデータを取得中..."):
            df, technical, fundamentals = load_stock_detail(ticker)
    except ValueError as e:
        st.error(f"エラー: {e}")
        return

    # 銘柄名ヘッダー
    company = fundamentals.get("会社名", "")
    st.markdown(f"### {ticker}　{company}")

    # チャート
    st.plotly_chart(build_chart(df, ticker), use_container_width=True)

    # シグナル
    signals = technical.get("シグナル", [])
    if signals:
        st.markdown("##### 📡 検出シグナル")
        for s in signals:
            if "買い" in s:
                st.success(s)
            elif "売り" in s:
                st.error(s)
            else:
                st.warning(s)

    # 指標テーブル（テクニカル／ファンダメンタル）
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### テクニカル指標")
        tech_rows = {k: v for k, v in technical.items() if k != "シグナル"}
        st.dataframe(pd.DataFrame(tech_rows.items(), columns=["指標", "値"]),
                     use_container_width=True, hide_index=True)
    with c2:
        st.markdown("##### ファンダメンタル指標")
        st.dataframe(pd.DataFrame(fundamentals.items(), columns=["項目", "値"]),
                     use_container_width=True, hide_index=True)

    # AI アドバイス
    st.markdown("##### 🤖 AI 投資アドバイス")
    if not os.getenv("GEMINI_API_KEY"):
        st.warning("GEMINI_API_KEY が未設定です。.env に設定すると AI アドバイスが利用できます。")
        return

    chat_key = f"chat_{ticker}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = None  # (advice_text, history)

    if st.button("アドバイスを生成", type="primary"):
        with st.spinner("Gemini が分析中..."):
            advice, history = get_ai_advice(ticker, technical, fundamentals, [])
            st.session_state[chat_key] = (advice, history)

    state = st.session_state[chat_key]
    if state:
        advice, history = state
        # 履歴（モデル発言）を表示
        for msg in history:
            role = "user" if msg["role"] == "user" else "assistant"
            # 初回のデータ込みプロンプトは表示しない
            text = msg["parts"][0]
            if role == "user" and text.startswith("以下の株式データを分析"):
                continue
            with st.chat_message(role):
                st.markdown(text)

        # 追加質問
        q = st.chat_input("追加で質問する（例: 損切りラインは？）")
        if q:
            history.append({"role": "user", "parts": [q]})
            with st.spinner("回答生成中..."):
                answer, history = get_ai_advice(ticker, technical, fundamentals, history)
            st.session_state[chat_key] = (answer, history)
            st.rerun()


# ---------- 編集 ----------

def render_editor():
    st.subheader("✏️ ポートフォリオ編集")
    st.caption("セルを直接編集できます。行の追加は最下行、削除は行を選択して Delete キー。")

    st.markdown("##### 保有株 (holdings.csv)")
    holdings_df = pd.DataFrame(portfolio.load_holdings(), columns=portfolio.HOLDINGS_COLUMNS)
    edited_h = st.data_editor(holdings_df, num_rows="dynamic", use_container_width=True,
                              key="edit_holdings")
    if st.button("💾 保有株を保存"):
        portfolio.save_holdings(edited_h.to_dict("records"))
        st.cache_data.clear()
        st.success("holdings.csv を保存しました。")

    st.divider()

    st.markdown("##### 監視リスト (watchlist.csv)")
    watch_df = pd.DataFrame(portfolio.load_watchlist(), columns=portfolio.WATCHLIST_COLUMNS)
    edited_w = st.data_editor(watch_df, num_rows="dynamic", use_container_width=True,
                              key="edit_watchlist")
    if st.button("💾 監視リストを保存"):
        portfolio.save_watchlist(edited_w.to_dict("records"))
        st.cache_data.clear()
        st.success("watchlist.csv を保存しました。")


# ---------- スクリーニング ----------

def render_screener():
    st.subheader("📡 上昇トレンド・スクリーニング")
    st.caption(
        "一目均衡表・基準線とMACDの直近クロスを個別に判定します。"
        "「買い」が多い銘柄ほど上位に表示されます。"
    )

    avail = universes.available_universes()
    if not avail:
        st.error("ユニバースCSVが見つかりません。`uv run python build_universes.py` で生成してください。")
        return

    labels = [f"{u['label']}（{u['count']}銘柄）" for u in avail]
    col1, col2 = st.columns([2, 1])
    with col1:
        sel = st.selectbox("対象ユニバース", labels)
    selected = avail[labels.index(sel)]

    big = selected["count"] > 400
    with col2:
        limit = st.number_input(
            "上位N銘柄に制限（0=全件）", min_value=0, max_value=5000,
            value=300 if big else 0, step=100,
            help="件数が多いユニバースは時間がかかります。コード順の先頭から制限します。",
        )

    names = universes.load_universe(selected["file"])
    tickers = list(names.keys())
    if limit and limit > 0:
        tickers = tickers[:limit]

    if big and (not limit or limit == 0):
        st.warning(f"⚠️ {len(tickers)}銘柄をスキャンします。数分〜十数分かかる場合があります。")

    only_buy = st.checkbox("買いシグナル点灯銘柄のみ表示", value=True)

    if st.button("🔍 スクリーニング実行", type="primary"):
        prog = st.progress(0.0, text="株価データを取得中...")

        def cb(done, total):
            prog.progress(min(done / total, 1.0), text=f"取得・判定中... {done}/{total}")

        with st.spinner(f"{selected['label']} をスキャン中..."):
            results = screener.screen(tickers, names, progress_callback=cb)
        prog.empty()
        st.session_state["screen_results"] = results
        st.session_state["screen_label"] = selected["label"]

    results = st.session_state.get("screen_results")
    if not results:
        st.info("「スクリーニング実行」を押すと日経225をスキャンします。")
        return

    rows = []
    for r in results:
        if only_buy and r["bull_score"] == 0:
            continue
        rows.append({
            "コード": r["ticker"],
            "銘柄名": r["name"],
            "現在値": r["price"],
            "MACD": screener.MACD_LABEL.get(r["macd"], "—"),
            "一目・基準線": screener.KIJUN_LABEL.get(r["kijun"], "—"),
            "買い数": r["bull_score"],
            "売り数": r["bear_score"],
        })

    if not rows:
        st.warning("条件に合致する銘柄はありませんでした。")
        return

    st.success(f"{len(rows)} 銘柄を表示中（買いシグナルの強い順）")

    def hl(row):
        if row["買い数"] >= 2:
            return ["background-color: rgba(38,166,154,0.18)"] * len(row)
        if row["買い数"] == 1:
            return ["background-color: rgba(38,166,154,0.07)"] * len(row)
        return [""] * len(row)

    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.apply(hl, axis=1).format({"現在値": "{:,.1f}"}),
        use_container_width=True, hide_index=True,
    )
    st.caption("※ 「個別分析」タブにコードを入力すると、チャートで詳細を確認できます。")


# ---------- メイン ----------

def main():
    st.title("📈 株価監視・売買アドバイスエージェント")
    st.caption("日本株・米国株対応 | テクニカル + ファンダメンタル + AI(Gemini) 分析")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 ダッシュボード", "🔍 個別分析", "📡 スクリーニング", "✏️ 編集"]
    )
    with tab1:
        render_dashboard()
    with tab2:
        render_detail()
    with tab3:
        render_screener()
    with tab4:
        render_editor()

    st.divider()
    st.caption("⚠️ 本ツールは情報提供のみを目的とし、投資勧誘ではありません。投資判断はご自身の責任で。")


if __name__ == "__main__":
    main()

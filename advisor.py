import os
import json
from google import genai
from google.genai import types


SYSTEM_PROMPT = """あなたは経験豊富な株式投資アドバイザーです。
提供されるテクニカル指標・ファンダメンタル指標・シグナルを元に、投資家へ分かりやすく実践的なアドバイスを行います。

以下の原則に従ってください：
- 投資リスクについて常に言及する
- 断定的な表現は避け、確率・可能性として提示する
- 短期・中長期の両観点から分析する
- 日本語で回答する
- 数値データを具体的に引用しながら説明する

免責事項：このアドバイスは情報提供目的のみであり、投資勧誘ではありません。
最終的な投資判断はご自身の責任でお願いします。"""


def _get_client() -> tuple[genai.Client, str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY が設定されていません。")
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    client = genai.Client(api_key=api_key)
    return client, model


def get_ai_advice(
    ticker: str,
    technical_summary: dict,
    fundamentals: dict,
    conversation_history: list,
) -> tuple[str, list]:
    """Gemini APIを使って売買アドバイスを生成（会話履歴対応）"""
    client, model = _get_client()

    context = f"""
## 分析対象: {ticker}

### テクニカル指標
{json.dumps(technical_summary, ensure_ascii=False, indent=2, default=str)}

### ファンダメンタル指標
{json.dumps(fundamentals, ensure_ascii=False, indent=2, default=str)}
"""

    if not conversation_history:
        user_text = f"""以下の株式データを分析して、投資アドバイスを提供してください。

{context}

以下の点を含めてください：
1. **現状分析**: 株価トレンドと主要指標の評価
2. **テクニカル判断**: 発生しているシグナルの解釈
3. **ファンダメンタル評価**: 割安・割高の判断
4. **売買タイミング**: 具体的な買い・売り・様子見の判断
5. **リスク要因**: 注意すべきポイント
"""
    else:
        user_text = conversation_history[-1]["parts"][0]
        conversation_history = conversation_history[:-1]

    history_contents = [
        types.Content(role=msg["role"], parts=[types.Part(text=msg["parts"][0])])
        for msg in conversation_history
    ]
    history_contents.append(
        types.Content(role="user", parts=[types.Part(text=user_text)])
    )

    response = client.models.generate_content(
        model=model,
        contents=history_contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=2048,
        ),
    )

    assistant_text = response.text

    updated_history = conversation_history + [
        {"role": "user", "parts": [user_text]},
        {"role": "model", "parts": [assistant_text]},
    ]

    return assistant_text, updated_history

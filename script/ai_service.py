import os
from typing import Any

from openai import OpenAI


QWEN_BASE_URL = os.getenv(
    "QWEN_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-plus")


def _build_emotion_context(emotion: str, confidence: float) -> str:
    if not emotion or emotion == "unknown" or confidence <= 0:
        return "当前没有可靠的摄像头表情信息。"

    return (
        f"摄像头表情识别结果可能偏向 {emotion}，"
        f"置信度约为 {confidence:.0%}。"
        "该结果可能存在误差，只可作为调整语气的轻量参考。"
    )


def _normalize_history(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []

    for item in (history or [])[-8:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()

        if role in {"user", "assistant"} and content:
            messages.append({
                "role": role,
                "content": content,
            })

    return messages


def generate_reply(
    user_message: str,
    emotion: str = "unknown",
    confidence: float = 0.0,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """调用 Qwen 生成适合数字人朗读的中文回复。"""

    user_message = str(user_message or "").strip()
    if not user_message:
        raise ValueError("识别文本为空，无法请求 Qwen。")

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未设置 DASHSCOPE_API_KEY。"
            "请在启动应用的同一终端中设置该环境变量。"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=QWEN_BASE_URL,
    )

    system_prompt = (
        "你是一个友好、自然、克制的中文数字人助手。"
    "回答通常控制在一到两句话，尽量不超过二十个汉字。"
    "使用适合直接朗读的口语表达。"
    "不要使用 Markdown、项目符号、表情符号或复杂符号。"

    "系统可能会向你提供摄像头表情识别结果。"
    "只要系统提示中存在有效的情绪名称和置信度，"
    "就表示你已经收到了摄像头识别结果。"
    "当用户询问你是否收到摄像头识别结果时，"
    "必须根据系统提供的情绪和置信度回答，"
        f"{_build_emotion_context(emotion, confidence)}"
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]
    messages.extend(_normalize_history(history))
    messages.append({
        "role": "user",
        "content": user_message,
    })

    response = client.chat.completions.create(
        model=QWEN_MODEL,
        messages=messages,
        temperature=0.7,
    )

    reply = response.choices[0].message.content
    if not reply or not reply.strip():
        raise RuntimeError("Qwen 返回内容为空。")

    return reply.strip()

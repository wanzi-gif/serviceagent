"""本地协议转换层：Anthropic Messages API → OpenAI Chat Completions。

背景：当前中转站只对 DeepSeek 模型开放 OpenAI 兼容接口，而项目使用
Anthropic SDK。这里提供一个最小 shim，把 SDK 发出的 /v1/messages 请求
翻译成 /v1/chat/completions，并把响应还原成 Anthropic Message 结构，
使业务代码和实验脚本不需要任何修改。

只实现项目实际用到的能力：system、text、tool_use、tool_result、usage。
不支持流式、图片和多模态。
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

UPSTREAM_BASE_URL = os.getenv("UPSTREAM_BASE_URL", "https://sub.wanzhao.top").rstrip("/")
UPSTREAM_MODEL = os.getenv("UPSTREAM_MODEL", "").strip()
TIMEOUT = float(os.getenv("RELAY_TIMEOUT", "180"))
# DeepSeek 是推理模型：调用方给的 256 token 预算可能被 reasoning 吃光，导致正文为空。
# 这里设置一个最小输出预算，避免意图识别和 Judge 拿到空响应。
MIN_MAX_TOKENS = int(os.getenv("RELAY_MIN_MAX_TOKENS", "768"))

app = FastAPI(title="Anthropic→OpenAI relay shim")


def _text_of(content: Any) -> str:
    """把 Anthropic 的字符串或文本块列表压平成纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return ""


def _convert_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        converted.append({
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return converted


def _convert_messages(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    system = payload.get("system")
    if system:
        messages.append({"role": "system", "content": _text_of(system)})

    for message in payload.get("messages", []):
        role = message.get("role", "user")
        content = message.get("content")

        # Anthropic 用 user 消息承载 tool_result，需要拆成 OpenAI 的 tool 角色。
        if role == "user" and isinstance(content, list):
            tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            if tool_results:
                for block in tool_results:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": _text_of(block.get("content")),
                    })
                continue

        if role == "assistant" and isinstance(content, list):
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            tool_calls = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_calls.append({
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    })
            converted: Dict[str, Any] = {"role": "assistant", "content": "\n".join(t for t in texts if t) or None}
            if tool_calls:
                converted["tool_calls"] = tool_calls
            messages.append(converted)
            continue

        messages.append({"role": role, "content": _text_of(content)})

    return messages


def _to_anthropic_response(data: Dict[str, Any], model: str) -> Optional[Dict[str, Any]]:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    blocks: List[Dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, str) and text.strip():
        blocks.append({"type": "text", "text": text})

    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw_args = function.get("arguments") or "{}"
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed = {}
        blocks.append({
            "type": "tool_use",
            "id": call.get("id", ""),
            "name": function.get("name", ""),
            "input": parsed if isinstance(parsed, dict) else {},
        })

    # 上游偶发返回空 choices 或只有 reasoning 的空正文；交给调用方重试，避免静默污染结果。
    if not blocks:
        return None

    finish = choice.get("finish_reason")
    stop_reason = {"tool_calls": "tool_use", "length": "max_tokens", "stop": "end_turn"}.get(finish, "end_turn")
    usage = data.get("usage") or {}
    return {
        "id": data.get("id", "msg_relay"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        },
    }


@app.post("/v1/messages")
async def messages(request: Request):
    payload = await request.json()
    model = UPSTREAM_MODEL or payload.get("model") or "deepseek-v4.1-flash"
    api_key = request.headers.get("x-api-key") or request.headers.get("authorization", "").replace("Bearer ", "")
    if not api_key:
        return JSONResponse({"type": "error", "error": {"type": "authentication_error", "message": "missing api key"}}, status_code=401)

    requested = int(payload.get("max_tokens", 1024) or 1024)
    body: Dict[str, Any] = {
        "model": model,
        "messages": _convert_messages(payload),
        "max_tokens": max(requested, MIN_MAX_TOKENS),
    }
    if payload.get("temperature") is not None:
        body["temperature"] = float(payload["temperature"])
    tools = _convert_tools(payload.get("tools"))
    if tools:
        body["tools"] = tools

    last_error = "empty upstream response"
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for attempt in range(3):
            try:
                response = await client.post(
                    f"{UPSTREAM_BASE_URL}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=body,
                )
            except Exception as ex:
                last_error = f"relay request failed: {ex}"
                await asyncio.sleep(1.5 * (attempt + 1))
                continue

            if response.status_code == 200:
                parsed = _to_anthropic_response(response.json(), model)
                if parsed is not None:
                    return JSONResponse(parsed)
                last_error = "empty upstream response"
            elif response.status_code == 429 or response.status_code >= 500:
                last_error = response.text[:500]
            else:
                return JSONResponse(
                    {"type": "error", "error": {"type": "api_error", "message": response.text[:500]}},
                    status_code=response.status_code,
                )
            await asyncio.sleep(1.5 * (attempt + 1))

    return JSONResponse(
        {"type": "error", "error": {"type": "api_error", "message": last_error}},
        status_code=502,
    )


@app.get("/health")
async def health():
    return {"status": "ok", "upstream": UPSTREAM_BASE_URL, "model": UPSTREAM_MODEL or "passthrough"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("RELAY_PORT", "18080")), log_level="warning")

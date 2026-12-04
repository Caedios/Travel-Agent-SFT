"""格式桥：Anthropic 消息 → OpenAI 消息（qwen chat template 吃的格式）

这是 ToolFactory.to_openai 的"消息层"对应物——当初 Anthropic 协议
让我们在转换侧省掉了消息重建，训练侧把它要了回来。
"""
import json


def messages_to_openai(system: str, messages: list[dict]) -> list[dict]:
    out = []
    if system:
        out.append({"role": "system", "content": system})

    for m in messages:
        role, content = m["role"], m["content"]

        # 形状1：纯字符串（常见于 user）
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            # 形状2：块列表 → text 拼 content，tool_use 转 tool_calls
            texts = [b["text"] for b in content if b.get("type") == "text"]
            tool_calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        # ★ arguments 必须是【字符串】不是 dict——OpenAI 协议的历史遗留
                        "arguments": json.dumps(b["input"], ensure_ascii=False),
                    },
                }
                for b in content if b.get("type") == "tool_use"
            ]
            msg = {"role": "assistant", "content": "\n".join(texts)}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            out.append(msg)

        elif role == "user":
            # 形状3：块列表 → tool_result 每块一条 tool 消息
            for b in content:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "content": str(b.get("content", ""))})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out
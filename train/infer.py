"""推理验证：微调模型是否学会了旅行助手行为 + tool_call 语法
运行（服务器）：
CUDA_VISIBLE_DEVICES=1 python -m train.infer_check --model out/qwen3-ft
"""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from util.common import get_root
get_root()

from agent.tool import create_tools
from dataprep.constant import get_system_prompt, get_user_info_text

# (用户问题, 期望的兜底行为, 期望的工具名或 None)
TEST_CASES = [
    ("我想去安庆旅游",        "工作流1", "search_travel_guide"),
    ("从当前位置到外滩怎么走", "工作流2", "query_route"),
    ("成都有什么豪华酒店？",   "工作流3", "recommend_hotels"),
    ("旅行必备物品有哪些？",   "工作流4", None),   # 直接回答
    ("如何护肤？",            "工作流5", None),   # 礼貌拒绝
]


def extract_tool_call(text: str):
    """从生成文本里抠 <tool_call> 块并验证 JSON 合法性"""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return "BAD_JSON"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(get_root() / "out" / "qwen3-ft"))
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).cuda().eval()

    # ★ 工具表用你自己的工厂出 OpenAI 格式——训练时模型见的就是这套 schema
    tools = create_tools(get_root() / "data" / "tools.json", "openai")

    user_info = get_user_info_text({
        "用户名字": "测试", "用户所处城市": "310000",
        "出发日期": "2026-12-05", "起点坐标": "121.4737,31.2304",
    })
    system = user_info + get_system_prompt()

    for question, tag, expect_tool in TEST_CASES:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": question}]
        ids = tok.apply_chat_template(messages, tools=tools,
                                      add_generation_prompt=True,
                                      tokenize=True, return_dict=False)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if not isinstance(ids, list):
            ids = list(ids)

        with torch.no_grad():
            out = model.generate(torch.tensor([ids]).cuda(),
                                 max_new_tokens=args.max_new_tokens,
                                 do_sample=False)   # 贪心：可复现
        text = tok.decode(out[0][len(ids):], skip_special_tokens=False)

        tool_call = extract_tool_call(text)
        verdict = "✅" if (expect_tool is None and tool_call is None
                           and ("旅行" in text or "抱歉" in text)) or \
                          (expect_tool and isinstance(tool_call, dict)
                           and tool_call.get("name") == expect_tool) else "❓"
        print(f"\n{verdict} [{tag}] {question}")
        print(f"  tool_call: {tool_call}")
        print(f"  生成前120字: {text[:120]!r}")


if __name__ == "__main__":
    main()
"""批量评测：微调模型 vs test 集 202 条的第一个决策点
CUDA_VISIBLE_DEVICES=1 python -m train.eval_test --model out/qwen3-ft
"""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from util.common import get_root
get_root()

from agent.tool import create_tools
from dataprep.constant import get_user_info_text, get_system_prompt


def expected_action(item):
    """标签 → 期望动作 ("text", None) 或 ("tool", 工具名)"""
    wf, ask = item["工作流"], item["是否追问"]
    if ask == "是":
        return ("text", None)                       # 追问类：第一动作必须是反问
    if wf == 1:
        return ("tool", "search_travel_guide")
    if wf == 2:
        return ("tool", "query_route")
    if wf == 3:
        q = item["用户问题"]
        if any(k in q for k in ("怎么样", "评价", "好不好", "值得住")):
            return ("tool", "get_hotel_reviews")
        return ("tool", "recommend_hotels")
    return ("text", None)                            # 工作流4/5


def extract_tool_call(text):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return "BAD_JSON"                            # 语法坏 = 动作错


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(get_root() / "out" / "qwen3-ft"))
    parser.add_argument("--max_new_tokens", type=int, default=200)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).cuda().eval()
    tools = create_tools(get_root() / "data" / "tools.json", "openai")

    with open(get_root() / "data" / "travel_assistant_test_dataset.json",
              encoding="utf-8") as f:
        items = json.load(f)

    stats = {}          # workflow -> [对, 总]
    errors = []
    for item in tqdm(items, desc="评测"):
        exp_kind, exp_tool = expected_action(item)
        wf = item["工作流"]
        stats.setdefault(wf, [0, 0])
        stats[wf][1] += 1

        system = get_user_info_text(item) + get_system_prompt()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": item["用户问题"]}]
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
                                 do_sample=False)
        text = tok.decode(out[0][len(ids):], skip_special_tokens=False)
        tc = extract_tool_call(text)
        pred = ("tool", tc.get("name")) if isinstance(tc, dict) else ("text", None)

        ok = pred == (exp_kind, exp_tool)
        if ok:
            stats[wf][0] += 1
        else:
            errors.append({"工作流": wf, "是否追问": item["是否追问"],
                           "问题": item["用户问题"],
                           "期望": f"{exp_kind}:{exp_tool}", "实际": f"{pred[0]}:{pred[1]}",
                           "生成摘录": text[:150]})

    print("\n===== 评测结果 =====")
    total_ok = total = 0
    for wf in sorted(stats):
        ok, n = stats[wf]
        total_ok, total = total_ok + ok, total + n
        print(f"工作流{wf}: {ok}/{n}  ({ok / n * 100:.1f}%)")
    print(f"总计:     {total_ok}/{total}  ({total_ok / total * 100:.1f}%)")

    err_path = get_root() / "out" / "eval_errors.json"
    with open(err_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    print(f"错题 {len(errors)} 条已写入 {err_path}")


if __name__ == "__main__":
    main()
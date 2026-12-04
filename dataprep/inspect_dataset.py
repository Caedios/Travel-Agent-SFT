"""验货员：把训练样本的 loss mask 肉眼可见化

跑在 train_multiturn.json 上，Qwen3-0.6B 分词器（CPU 即可）。
运行：python -X utf8 -m dataprep.inspect_dataset --index 4
"""
import argparse
import json

from util.common import get_root
get_root()

from transformers import AutoTokenizer

from dataprep.messages_bridge import messages_to_openai


def build_sample(item, tokenizer, max_seq_length=20000, only_last_assistant=True):
    """一条 Anthropic 样本 → (input_ids, mask)。
    only_last_assistant=True：只 mask 最后一个 assistant 段
    ——拆分数据（train_multiturn 前缀样本）必须配这个模式，
    否则早期回合会被重复监督（一体两面那课的配对约定）。"""
    messages = messages_to_openai(item["system"], item["messages"])

    def render(msgs):
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False,
            return_dict=False)
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if not isinstance(out, list):
            out = list(out)
        return out

    full_ids = render(messages)
    total = len(full_ids)

    # 前缀差分收集 assistant 区间
    spans = []
    prev_len = 0
    for i, msg in enumerate(messages):
        cur_len = len(render(messages[:i + 1]))
        if msg["role"] == "assistant":
            spans.append((prev_len, cur_len))
        prev_len = cur_len

    if only_last_assistant and spans:
        spans = [spans[-1]]           # ★ 只保留最后一个

    mask = [False] * total
    for s, e in spans:
        for t in range(s, e):
            mask[t] = True

    if total > max_seq_length:
        cut = total - max_seq_length
        full_ids, mask = full_ids[cut:], mask[cut:]

    return full_ids, mask

def render_readable(tokenizer, input_ids, mask):
    """按 mask 的连续段 decode，参与 loss 的段用 ⟦⟧ 包住——一眼看清谁被打分"""
    parts, i = [], 0
    while i < len(input_ids):
        j = i
        while j < len(input_ids) and mask[j] == mask[i]:
            j += 1
        text = tokenizer.decode(input_ids[i:j], skip_special_tokens=False)
        parts.append(f"⟦{text}⟧" if mask[i] else text)
        i = j
    return "".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=4,
                        help="样本下标（4 = 第一条 4 消息的工具往返样本）")
    parser.add_argument("--model", type=str,
                        default=str(get_root() / "models" / "qwen3-0.6b"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    with open(get_root() / "data" / "train_multiturn.json", encoding="utf-8") as f:
        data = json.load(f)

    item = data[args.index]
    input_ids, mask = build_sample(item, tokenizer)
    n_loss = sum(mask)
    print(f"样本 #{args.index} / {len(data)}：共 {len(input_ids)} token，"
          f"{n_loss} 个参与 loss（{n_loss / len(input_ids) * 100:.1f}%）")
    print("=" * 60)
    print(render_readable(tokenizer, input_ids, mask))
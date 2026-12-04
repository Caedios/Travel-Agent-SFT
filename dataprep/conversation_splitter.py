"""多轮拆分增强：一条带工具的长轨迹 → 每回合一个训练样本

规则（对照原项目 conversation_splitter.py）：
  - 无工具消息的对话整条保留，不拆
  - 有工具：在每个 assistant 回合处切一刀，保留"从头到该回合"的前缀
  - 最后一轮前缀额外复制 2 份（总共 3 份，给最终整合回答三倍权重）
"""
import copy
import json

def _has_tool_traffic(messages) -> bool:
    """消息列表里是否出现工具往来（tool_use 块 / tool_result 块）"""
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue                          # 纯字符串 user 消息，跳过
        for block in content:
            if block.get("type") in ("tool_use", "tool_result"):
                return True
    return False


def split_conversation(item: dict) -> list[dict]:
    """
    单条转换结果 {"system":..., "messages":[...]} → 拆分后的样本列表
    无工具 → [原样]；有工具 → 每 assistant 一刀 + 末轮 ×3
    """
    messages = item["messages"]

    if not _has_tool_traffic(messages):
        return [item]                         # 原样（不 deepcopy：调用方负责输入不再被改）

    # 找出所有 assistant 消息的下标
    assistant_indices = [i for i, m in enumerate(messages)
                         if m.get("role") == "assistant"]
    if not assistant_indices:
        return [item]                         # 防御：有工具却无 assistant（理论上不存在）

    samples = []
    for pos in assistant_indices:
        sample = {
            "system": item["system"],
            "messages": copy.deepcopy(messages[:pos + 1]),   # ★ 到该回合为止的前缀
        }
        samples.append(sample)
        if pos == assistant_indices[-1]:
            samples.append(copy.deepcopy(sample))            # 末轮 ×3
            samples.append(copy.deepcopy(sample))

    return samples

def split_dataset(items: list[dict]) -> tuple[list[dict], dict]:
    """
    批量拆分。返回 (拆分结果, 统计信息)
    """
    result = []
    kept_as_is = split_count = 0

    for item in items:
        parts = split_conversation(item)
        if len(parts) == 1 and parts[0] is item:
            kept_as_is += 1                   # 无工具，原样保留的
        else:
            split_count += 1                  # 被拆分的对话数
        result.extend(parts)

    stats = {
        "original": len(items),
        "kept_as_is": kept_as_is,
        "split": split_count,
        "final": len(result),
        "expansion": round(len(result) / len(items), 2) if items else 0,
    }
    return result, stats

if __name__ == "__main__":
    from util.common import get_root
    get_root()

    # 1. 合并批次（★ 与原项目的差异：它读单一大文件，你的管线按批落盘——
    #    输入是"数组的数组"，必须先摊平）
    batch_dir = get_root() / "data" / "converted_data_train"
    files = sorted(batch_dir.glob("converted_batch_*.json"))
    items = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            items.extend(json.load(fh))
    print(f"合并 {len(files)} 个批次，共 {len(items)} 条对话")

    # 2. 拆分
    result, stats = split_dataset(items)
    print(f"统计: {json.dumps(stats, ensure_ascii=False)}")

    # 3. 落盘
    out = get_root() / "data" / "train_multiturn.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"已写入 {out}")
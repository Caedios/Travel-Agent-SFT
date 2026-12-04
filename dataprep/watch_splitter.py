"""观察脚本：肉眼理解 conversation_splitter 两个函数的行为（与复刻无关，纯学习）

不是 pytest——没有断言，只有结构化打印。
每个函数跑两遍：先跑【无工具】输入，再跑【有工具】输入，对照输出看差异。

运行：python -X utf8 -m dataprep.watch_splitter
"""
import json

from dataprep.conversation_splitter import split_conversation, split_dataset


# ---------- 和测试同款的消息工厂（数据形状就是协议形状） ----------

def _user_text(t):
    return {"role": "user", "content": t}

def _assistant_text(t):
    return {"role": "assistant", "content": [{"type": "text", "text": t}]}

def _assistant_tool(name):
    return {"role": "assistant", "content": [
        {"type": "tool_use", "id": f"tu_{name}", "name": name, "input": {"q": name}},
    ]}

def _tool_result(name):
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": f"tu_{name}", "content": f"{name}的结果"},
    ]}


# ---------- 打印辅助：把一条消息压成一行 ----------

def brief(m):
    """消息 → 一行摘要。u(文本) / A[工具名] / r(结果) / A(文本)"""
    role = {"user": "u", "assistant": "A"}[m["role"]]
    c = m["content"]
    if isinstance(c, str):
        return f"{role}({c})"
    parts = []
    for b in c:
        t = b["type"]
        if t == "text":
            parts.append(f"{role}({b['text']})")
        elif t == "tool_use":
            parts.append(f"{role}[调 {b['name']}]")
        elif t == "tool_result":
            parts.append(f"{role}({b['content'][:12]})")
    return " ".join(parts)


def show(title, item):
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print(f"输入（{len(item['messages'])} 条消息）:")
    for m in item["messages"]:
        print(f"  {brief(m)}")


# ---------- 第一幕：split_conversation ----------

print("#" * 60)
print("# 第一幕：split_conversation（单条拆分）")
print("#" * 60)

# 场景1：无工具的闲聊
plain = {"system": "S", "messages": [
    _user_text("你好"),
    _assistant_text("你好！有什么可以帮你？"),
]}
show("场景1：无工具闲聊", plain)
result = split_conversation(plain)
print(f"拆分结果：{len(result)} 个样本（无工具 → 原样保留，不拆）")
for i, s in enumerate(result):
    print(f"  样本{i}: {[brief(m) for m in s['messages']]}")
print(f"  身份验证: result[0] is 原对象 → {result[0] is plain}")

# 场景2：安庆式两步工具链
tool_chat = {"system": "S", "messages": [
    _user_text("安庆怎么玩"),
    _assistant_tool("search_travel_guide"),
    _tool_result("search_travel_guide"),
    _assistant_tool("get_weather_info"),
    _tool_result("get_weather_info"),
    _assistant_text("最终旅行计划"),
]}
show("场景2：两步工具链（攻略→天气→回答）", tool_chat)
result = split_conversation(tool_chat)
print(f"拆分结果：{len(result)} 个样本（3 个 assistant 回合 → 3 个前缀 + 末轮复制 2 份）")
for i, s in enumerate(result):
    tag = "  ← 额外复制的两份（同内容，×3 权重）" if i >= 3 else ""
    print(f"  样本{i}（{len(s['messages'])} 条）: {[brief(m) for m in s['messages']]}{tag}")

# 场景3：deepcopy 的独立性，肉眼版
print(f"\n{'=' * 60}")
print("场景3：独立性实验——改掉样本0的攻略参数，别的样本动不动？")
result = split_conversation(tool_chat)
result[0]["messages"][1]["content"][0]["input"]["q"] = "被我改了"
print(f"  样本0 攻略参数: {result[0]['messages'][1]['content'][0]['input']['q']}")
print(f"  样本1 攻略参数: {result[1]['messages'][1]['content'][0]['input']['q']}")
print(f"  原对话攻略参数: {tool_chat['messages'][1]['content'][0]['input']['q']}")

# ---------- 第二幕：split_dataset ----------

print(f"\n{'=' * 60}")
print("# 第二幕：split_dataset（批量 + 统计）")
print("#" * 60)

result, stats = split_dataset([plain, tool_chat, tool_chat, plain])
print(f"输入: 2 条闲聊 + 2 条工具链 = 4 条对话")
print(f"统计: {json.dumps(stats, ensure_ascii=False)}")
print(f"手算对照: 闲聊各出 1 样本(2) + 工具链各出 5 样本(10) = 12 条")
print(f"实际: {len(result)} 条  →  对得上: {len(result) == 12}")
print(f"expansion = {stats['expansion']} 的含义: 平均每条原始对话膨胀成 {stats['expansion']} 个训练样本")

# ---------- 第三幕：预告——全量心算 ----------

print(f"\n{'=' * 60}")
print("# 第三幕：预告（不动手，纯心算）")
print("#" * 60)
print("""
你的 808 条 train 里：
  - 597 条含工具，假设平均 3 个 assistant 回合 → 每条约出 3+2=5 个样本
  - 211 条无工具 → 每条 1 个样本
  - 预估: 597×5 + 211×1 ≈ 3196 条
跑完真正的主入口后，对照实际的 expansion 是多少——
回合数估计偏了（有的对话 4-5 个回合）数字会更高。
""")

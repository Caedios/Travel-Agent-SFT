# tests/dataprep/test_conversation_splitter.py
"""多轮拆分的单元测试——每个用例钉住一条行为契约"""

from dataprep.conversation_splitter import split_conversation, split_dataset

# ---------- 迷你消息工厂：拼出 Anthropic 协议的真实形状 ----------


def _user_text(t):
    return {"role": "user", "content": t}            # 字符串 content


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


def _plain_chat():
    """无工具闲聊：user 问 → assistant 答"""
    return {"system": "S", "messages": [_user_text("你好"), _assistant_text("你好！")]}


def _tool_chat():
    """安庆式两步工具链：攻略 → 天气 → 最终回答（6 条消息，3 个 assistant 回合）"""
    return {"system": "S", "messages": [
        _user_text("安庆怎么玩"),
        _assistant_tool("search_travel_guide"),
        _tool_result("search_travel_guide"),
        _assistant_tool("get_weather_info"),
        _tool_result("get_weather_info"),
        _assistant_text("最终旅行计划"),
    ]}


# ---------- split_conversation ----------


def test_plain_chat_unchanged():
    """契约①：无工具对话整条保留，且是【原对象本身】（不是副本）"""
    item = _plain_chat()
    result = split_conversation(item)
    assert len(result) == 1
    assert result[0] is item          # 身份断言——"原样保留"的语义就是不复制


def test_tool_chat_splits_at_each_assistant():
    """契约②：3 个 assistant 回合 → 3 个前缀样本，长度 2/4/6，都以 assistant 结尾"""
    result = split_conversation(_tool_chat())
    assert [len(s["messages"]) for s in result[:3]] == [2, 4, 6]
    for s in result:
        assert s["messages"][-1]["role"] == "assistant"    # 每个样本以 assistant 收尾
        assert s["system"] == "S"                          # system 带进每个样本
    # 第一个样本教"发起攻略调用"，最后的前缀以最终回答收尾
    assert result[0]["messages"][-1]["content"][0]["name"] == "search_travel_guide"
    assert result[2]["messages"][-1]["content"][0]["text"] == "最终旅行计划"


def test_last_assistant_tripled():
    """契约③：最终回答的前缀共 3 份（额外复制 2 份，三倍权重）"""
    result = split_conversation(_tool_chat())
    assert len(result) == 5                                    # 3 前缀 + 2 复制
    assert result[2]["messages"] == result[3]["messages"] == result[4]["messages"]


def test_samples_are_independent():
    """契约④：样本之间、样本与原对话之间互不影响（deepcopy 生效）"""
    item = _tool_chat()
    result = split_conversation(item)

    # 改第 1 个样本的最终回答 → 末三份不受影响，原对话也不受影响
    result[0]["messages"][-1]["content"][0]["input"]["q"] = "被改了"
    assert "被改了" not in str(result[2])
    assert "被改了" not in str(item)

    # 改末三份中的第 1 份 → 另两份不受影响（[sample]*3 假复制陷阱）
    result[2]["messages"][-1]["content"][0]["text"] = "也被改了"
    assert result[3]["messages"][-1]["content"][0]["text"] == "最终旅行计划"


def test_followup_conversation_kept_whole():
    """契约⑤（记录原项目盲区）：追问对话无工具 → 整条保留不拆
    在'只训最后一条assistant'的设定下，反问回合不会成为损失目标"""
    item = {"system": "S", "messages": [
        _user_text("帮我安排住宿"),
        _assistant_text("请问您想在哪个城市？"),      # 反问
        _user_text("宁波，预算320元"),
        _assistant_text("好的，为您推荐……"),
    ]}
    result = split_conversation(item)
    assert len(result) == 1 and len(result[0]["messages"]) == 4


# ---------- split_dataset ----------


def test_dataset_stats_mixed():
    """契约⑥：混合输入的统计——1 条闲聊(1样本) + 1 条工具链(5样本)"""
    result, stats = split_dataset([_plain_chat(), _tool_chat()])
    assert stats == {"original": 2, "kept_as_is": 1, "split": 1,
                     "final": 6, "expansion": 3.0}
    assert len(result) == 6


def test_dataset_empty():
    """契约⑦：空输入不炸，扩展倍数为 0"""
    result, stats = split_dataset([])
    assert result == [] and stats["expansion"] == 0
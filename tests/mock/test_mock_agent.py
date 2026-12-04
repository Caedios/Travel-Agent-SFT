# -*- coding: utf-8 -*-
"""
MockAgent 单元测试（pytest 版）
运行: python -X utf8 -m pytest test_mock_agent_pytest.py -v
"""
import pytest
from mock.mock_agent import MockAgent, drive   # ← 改成你的 MockAgent 所在文件名


# ---------- call_function ----------
@pytest.mark.parametrize("name,want", [
    ("search_travel_guide", "杭州攻略：西湖、灵隐寺、宋城……（占位，长度>50用于触发天气链）" * 3),
    ("get_weather_info", "9/20 晴 25℃，9/21 小雨 22℃"),
    ("query_route", "步行15分钟 / 公交3站 / 驾车8分钟"),
    ("recommend_hotels", "推荐：XX酒店，位置：市中心，价格：300元"),
    ("get_hotel_reviews", "XX酒店评价：4.8分，干净、服务好"),
])
def test_call_function_known_tools(agent, name, want):
    assert agent.call_function(name, {}) == want


def test_call_function_unknown_tool(agent):
    assert agent.call_function("nope", {}) == "未知工具"


def test_call_log_records_order(agent):
    drive(agent, "推荐酒店")
    assert [c[0] for c in agent.call_log] == ["recommend_hotels", "get_hotel_reviews"]


# ---------- _tool_use ----------
def test_tool_use_structure(agent):
    tu = agent._tool_use("x", {"a": 1})
    assert tu["type"] == "tool_use"
    assert tu["id"].startswith("toolu_")
    assert tu["name"] == "x"
    assert tu["input"] == {"a": 1}


def test_tool_use_ids_unique(agent):
    tu1 = agent._tool_use("a", {})
    tu2 = agent._tool_use("b", {})
    assert tu1["id"] != tu2["id"]


# ---------- _plan_for ----------
@pytest.mark.parametrize("text,want", [
    ("推荐上海500元的酒店", ["recommend_hotels", "get_hotel_reviews"]),
    ("我想去杭州旅游，帮我制定旅行计划", ["search_travel_guide", "get_weather_info"]),
    ("从故宫到颐和园怎么走", ["query_route"]),
])
def test_plan_for_tools(agent, text, want):
    assert [s[0] for s in agent._plan_for(text)["steps"]] == want


def test_plan_hotel_final_text(agent):
    assert "酒店" in agent._plan_for("推荐上海500元的酒店")["final_text"]


def test_plan_no_tools(agent):
    assert agent._plan_for("你好")["steps"] == []


# ---------- process_user_input ----------
def test_process_user_input_starts_history(agent):
    msg = agent.process_user_input("推荐酒店")
    assert agent.conversation_history[0] == {"role": "user", "content": "推荐酒店"}
    assert agent._pending_plan is not None
    assert msg["role"] == "assistant"
    assert msg["content"][0]["type"] == "tool_use"


# ---------- submit_tool_results 校验 ----------
def test_submit_rejects_wrong_id(agent):
    agent.process_user_input("推荐酒店")   # 产生 pending tool_use
    with pytest.raises(ValueError):
        agent.submit_tool_results([
            {"type": "tool_result", "tool_use_id": "wrong", "content": "x"}
        ])


# ---------- drive 端到端 ----------
def test_drive_hotel_structure(agent):
    final = drive(agent, "推荐酒店")
    roles = [m["role"] for m in agent.conversation_history]
    assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert final["content"][0]["type"] == "text"


def test_drive_travel_structure(agent):
    drive(agent, "我想去杭州旅游")
    roles = [m["role"] for m in agent.conversation_history]
    assert len(roles) == 6
    assert roles[::2] == ["user", "user", "user"]
    assert roles[1::2] == ["assistant", "assistant", "assistant"]


def test_drive_route_structure(agent):
    drive(agent, "从故宫到颐和园怎么走")
    roles = [m["role"] for m in agent.conversation_history]
    assert roles == ["user", "assistant", "user", "assistant"]


def test_drive_chat_no_tools(agent):
    final = drive(agent, "你好")
    assert agent.call_log == []
    assert len(agent.conversation_history) == 2
    assert final["content"][0]["text"] == "请告诉我您想去哪个城市旅行？"


def test_tool_result_ids_match_tool_use_ids(agent):
    """Anthropic 协议核心：每个 tool_result 必须对应一个 tool_use"""
    drive(agent, "推荐酒店")
    hist = agent.conversation_history
    use_ids = [
        b["id"] for m in hist if m["role"] == "assistant"
        for b in m["content"] if b["type"] == "tool_use"
    ]
    result_ids = [
        b["tool_use_id"] for m in hist
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"] if b["type"] == "tool_result"
    ]
    assert use_ids == result_ids


# ---------- bug① 暴露：条件推进失效 ----------
# @pytest.mark.xfail(reason="bug①：advance_rule 参数错位，第一步无结果时仍继续第二步", strict=True)
def test_bug1_advance_rule_should_block_when_no_hotel(agent):
    def fake(name, args):
        agent.call_log.append((name, args))   # 自己记录一次，避免重复
        if name == "recommend_hotels":
            return "抱歉，暂时没有匹配的结果"   # 不含"酒店"
        return "占位结果"

    agent.call_function = fake
    drive(agent, "推荐酒店")
    assert [c[0] for c in agent.call_log] == ["recommend_hotels"]
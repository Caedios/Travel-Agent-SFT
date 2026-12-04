"""用 FakeClient 验证 AnthropicAgent 的接口与协议，不调用真实 API"""
import json
from dataclasses import dataclass, field
from typing import Any

from agent.real_agent import AnthropicAgent
from mock.mock_agent import drive


# ---------- 伪造 Anthropic SDK 的 response / block ----------
@dataclass
class FakeBlock:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)

    def model_dump(self):
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class FakeResponse:
    content: list
    stop_reason: str


class FakeMessages:
    """按脚本依次返回 response，并记录每次调用的参数"""

    def __init__(self, script):
        self.script = script
        self.i = 0
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        resp = self.script[self.i]
        self.i += 1
        return resp


class FakeClient:
    def __init__(self, script):
        self.messages = FakeMessages(script)


def make_agent(script, tools=None):
    client = FakeClient(script)
    agent = AnthropicAgent(
        "张三", "101010100", "2025-09-20~2025-09-20", "116.48,39.99",
        system="你是旅行助手", tools=tools or [], client=client,
    )
    return agent, client


def test_interface_and_protocol():
    """模型先输出 tool_use，回填 tool_result 后输出 text —— drive 应完整走完"""
    script = [
        # 第 1 次 create：模型决定调工具
        FakeResponse(
            [FakeBlock(type="tool_use", id="toolu_1", name="query_route", input={"end_location": "颐和园"})],
            "tool_use",
        ),
        # 第 2 次 create：回填 tool_result 后，模型输出最终文本
        FakeResponse([FakeBlock(type="text", text="路线如下……")], "end_turn"),
    ]
    agent, client = make_agent(script)

    final = drive(agent, "从故宫到颐和园怎么走")

    # 最终回复是文本
    assert final["content"][0]["type"] == "text"
    # system 是顶层参数，不在 messages 里
    first_call = client.messages.calls[0]
    assert first_call["system"] == "你是旅行助手"
    assert all(m["role"] != "system" for m in first_call["messages"])
    # 协议：tool_use / tool_result 配对
    hist = agent.conversation_history
    use_ids = [b["id"] for m in hist if m["role"] == "assistant"
               for b in m["content"] if b.get("type") == "tool_use"]
    res_ids = [b["tool_use_id"] for m in hist if m["role"] == "user"
               and isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    assert use_ids == res_ids == ["toolu_1"]


def test_tools_format_passed_to_api(tmp_path):
    """工厂转换后的 tools 被正确传给 API（Anthropic 格式）"""
    tools_file = tmp_path / "tools.json"
    tools_file.write_text(json.dumps([{
        "name": "foo", "description": "d",
        "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}},
    }], ensure_ascii=False), encoding="utf-8")

    script = [FakeResponse([FakeBlock(type="text", text="hi")], "end_turn")]
    agent, client = make_agent(script, tools=str(tools_file))

    agent.process_user_input("你好")

    sent_tools = client.messages.calls[0]["tools"]
    assert sent_tools[0]["name"] == "foo"
    assert "input_schema" in sent_tools[0]
    assert "function" not in sent_tools[0]          # 不是 OpenAI 的包装格式

def test_call_function_dispatch():
    agent = AnthropicAgent.__new__(AnthropicAgent)          # 不走 __init__，不建 client
    agent.user_info = {"city_id": "101281401", "start_coordinates": "114.69,23.74"}
    called = {}
    agent._get_weather_info = lambda loc, date, days=1: called.update(args=(loc, date, days)) or "天气OK"

    assert agent.call_function("get_weather_info",
                               {"location": "安庆", "start_date": "2026-12-01"}) == "天气OK"
    assert called["args"] == ("安庆", "2026-12-01", 1)     # 默认 num_days=1 生效



def test_call_api_retries_then_succeeds(monkeypatch):
    """前两次抛错、第三次成功：拿到结果且总共调了 3 次"""
    agent = AnthropicAgent.__new__(AnthropicAgent)
    agent.system, agent.tools, agent.model = "s", [], "test"
    agent.conversation_history = [{"role": "user", "content": "hi"}]

    calls = {"n": 0}
    class Resp:
        content, stop_reason = [], "end_turn"
    class FlakyClient:
        class messages:
            @staticmethod
            def create(**kw):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise RuntimeError("模拟网关抖动")
                return Resp()
    agent.client = FlakyClient()

    monkeypatch.setattr("time.sleep", lambda s: None)     # 测试不真等退避
    resp = agent._call_api()
    assert calls["n"] == 3 and resp.stop_reason == "end_turn"


def test_call_api_raises_after_retries_exhausted(monkeypatch):
    """永远失败：重试 3 次后把最后的异常抛出去"""
    agent = AnthropicAgent.__new__(AnthropicAgent)
    agent.system, agent.tools, agent.model = "s", [], "test"
    agent.conversation_history = [{"role": "user", "content": "hi"}]

    calls = {"n": 0}
    class DeadClient:
        class messages:
            @staticmethod
            def create(**kw):
                calls["n"] += 1
                raise RuntimeError("网关彻底挂了")
    agent.client = DeadClient()
    monkeypatch.setattr("time.sleep", lambda s: None)

    import pytest
    with pytest.raises(RuntimeError, match="网关彻底挂了"):
        agent._call_api()
    assert calls["n"] == 3
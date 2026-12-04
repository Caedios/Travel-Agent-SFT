from dataprep.messages_bridge import messages_to_openai


def test_bridge_simple_chat():
    msgs = messages_to_openai("你是助手", [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": [{"type": "text", "text": "你好！"}]},
    ])
    assert msgs == [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
    ]


def test_bridge_tool_roundtrip():
    msgs = messages_to_openai("S", [
        {"role": "user", "content": "查天气"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "我查一下"},
            {"type": "tool_use", "id": "tu_1", "name": "get_weather_info",
             "input": {"location": "安庆", "num_days": 3}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "晴 18-26℃"},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "出行愉快"}]},
    ])
    assert len(msgs) == 5                       # 1 system + user + assistant + tool + assistant
    a = msgs[2]
    assert a["content"] == "我查一下"
    assert a["tool_calls"][0]["function"]["name"] == "get_weather_info"
    # ★ arguments 是 JSON 字符串不是 dict（OpenAI 协议的坑）
    assert a["tool_calls"][0]["function"]["arguments"] == '{"location": "安庆", "num_days": 3}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "tu_1", "content": "晴 18-26℃"}


def test_bridge_no_system():
    assert messages_to_openai("", [{"role": "user", "content": "hi"}]) == [
        {"role": "user", "content": "hi"}]
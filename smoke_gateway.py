"""网关连通性冒烟测试（碰真实网络，勿放进 tests/）

阶段1：纯文本往返 —— 验证 base_url / ECNU_API_KEY / 模型名
阶段2：工具往返   —— 验证 glm-5.3-flash 能否走通 Anthropic tool 协议

运行：python -X utf8 smoke_gateway.py
"""
import sys
import traceback

from util.common import get_root
get_root()   # 关键：触发 load_dotenv，必须在实例化 AnthropicAgent 之前

from agent.real_agent import AnthropicAgent
from mock.mock_agent import drive   # 接口对齐，直接复用


def _texts(msg):
    return "".join(b.get("text", "") for b in msg["content"] if b.get("type") == "text")


def phase1():
    print("=" * 40, "\n[阶段1] 纯文本连通")
    agent = AnthropicAgent(
        user_name="smoke", user_city_id="310000",
        travel_date_range=("2026-11-25", "2026-11-26"),
        start_coordinates=(121.397, 31.217),
        system="你是连通性测试助手，请只用一句话回答。",
        tools=[],
    )
    base = str(agent.client.base_url)
    print("model    =", agent.model)
    print("base_url =", base)
    assert "api.anthropic.com" not in base, f"base_url 没生效（base_url bug 未修？）: {base}"

    msg = agent.process_user_input("你好，用一句话介绍你自己")
    reply = _texts(msg)
    assert reply.strip(), f"回复为空: {msg}"
    print("回复     =", reply)
    print("[PASS] 阶段1")


def phase2():
    print("=" * 40, "\n[阶段2] 工具往返（占位 call_function）")
    agent = AnthropicAgent(
        user_name="smoke", user_city_id="310000",
        travel_date_range=("2026-11-25", "2026-11-26"),
        start_coordinates=(121.397, 31.217),
        system="你是旅行助手。需要查询信息时必须调用工具，禁止编造。",
        tools=get_root() / "data" / "tools.json",   # 路径 → 工厂自动转 anthropic 格式
    )
    final = drive(agent, "帮我查一下上海 2026-11-26 的天气")

    # 冒烟断言：只查结构不变量，不断言内容
    history = agent.conversation_history
    tu_ids, tr_ids = [], []
    for m in history:
        if not isinstance(m["content"], list):
            continue
        if m["role"] == "assistant":
            tu_ids += [b["id"] for b in m["content"] if b.get("type") == "tool_use"]
        elif m["role"] == "user":
            tr_ids += [b["tool_use_id"] for b in m["content"] if b.get("type") == "tool_result"]

    assert tu_ids, "模型没有发出 tool_use —— 网关可能不支持 Anthropic tool 协议，回复见下"
    assert sorted(tu_ids) == sorted(tr_ids), f"tool_use/tool_result 不配对: {tu_ids} vs {tr_ids}"
    roles = [m["role"] for m in history]
    assert all(a != b for a, b in zip(roles, roles[1:])), f"role 不交替: {roles}"

    print("工具调用数 =", len(tu_ids))
    print("最终回复   =", _texts(final)[:80])
    print("--- 完整轨迹 ---")
    for m in history:
        kinds = ([b["type"] for b in m["content"]]
                 if isinstance(m["content"], list) else ["<text>"])
        print(f"  {m['role']:9s} {kinds}")
    print("[PASS] 阶段2")


if __name__ == "__main__":
    try:
        phase1()
        phase2()
        print("\n全部通过 ✅")
    except AssertionError as e:
        print(f"\n[FAIL] {e}")
        sys.exit(1)
    except Exception as e:
        print("\n[ERROR]", type(e).__name__, e)
        traceback.print_exc()
        sys.exit(1)
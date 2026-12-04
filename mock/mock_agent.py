import re
import uuid


class MockAgent:
    """离线替身：模拟 qwen-plus 的工具决策，严格遵循 Anthropic Messages 多轮 tool_result 往返协议。

    接口约定：
      - process_user_input(text)                 -> assistant message dict（可能含 tool_use，等待 tool_result）
      - submit_tool_results(tool_result_blocks)  -> assistant message dict（喂入 tool_result 后继续决策）
    返回值统一为 {"role": "assistant", "content": [...]}
    """

    def __init__(self, user_name, user_city_id, travel_date_range, start_coordinates):
        self.user_info = {
            "name": user_name, "city_id": user_city_id,
            "travel_date_range": travel_date_range, "start_coordinates": start_coordinates,
        }
        self.conversation_history = []   # 完整的 Anthropic 风格消息列表
        self.call_log = []               # 调试用：记录真实调用顺序
        self._pending_plan = None        # 当前对话的「计划」：待执行的工具链 + 最终话术
        """形如
        
        """
        self._plan_step = 0              # 已推进到第几步
        self._pending_tool_use_id = None # 等待回填的 tool_use.id

    # ---------- 工具执行层（模拟真实工具返回；由调用方触发） ----------
    def call_function(self, function_name, arguments):
        self.call_log.append((function_name, arguments))
        return {
            "search_travel_guide": "杭州攻略：西湖、灵隐寺、宋城……（占位，长度>50用于触发天气链）" * 3,
            "get_weather_info": "9/20 晴 25℃，9/21 小雨 22℃",
            "query_route": "步行15分钟 / 公交3站 / 驾车8分钟",
            "recommend_hotels": "推荐：XX酒店，位置：市中心，价格：300元",
            "get_hotel_reviews": "XX酒店评价：4.8分，干净、服务好",
        }.get(function_name, "未知工具")

    # ---------- 构造 tool_use 块 ----------
    @staticmethod
    def _tool_use(name, arguments):
        return {
            "type": "tool_use",
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": arguments,
        }

    # ---------- 决定「计划」：把用户输入翻译成工具链 + 最终话术 ----------
    def _plan_for(self, text):
        if "酒店" in text or "住宿" in text:
            return {
                "steps": [
                    ("recommend_hotels", {"requirements": text}),
                    ("get_hotel_reviews", {"hotel_name": "XX酒店"}),
                ],
                "final_text": "为您推荐以下酒店及用户评价……",
                # 条件推进：第一步结果里含「酒店」才继续第二步
                "advance_rule": lambda step_idx, last_result: "酒店" in last_result,
            }
        if any(k in text for k in ["旅游", "攻略", "景点", "旅行计划"] ) or re.match(r".*去.{2,6}$", text):
            return {
                "steps": [
                    ("search_travel_guide", {"location": "杭州", "search_mode": "hybrid"}),
                    ("get_weather_info", {"location": "杭州", "start_date": "2025-09-20", "num_days": 5}),
                ],
                "final_text": "为您制定如下旅行计划（含每日天气）……",
                "advance_rule": lambda step_idx, last_result: True,
            }
        if any(k in text for k in ["怎么走", "路线", "如何到达"]):
            return {
                "steps": [
                    ("query_route", {"start_location": "故宫", "end_location": "颐和园"}),
                ],
                "final_text": "路线如下……",
                "advance_rule": lambda step_idx, last_result: True,
            }
        # 反问/拒答：无工具
        return {
            "steps": [],
            "final_text": "请告诉我您想去哪个城市旅行？",
            "advance_rule": lambda step_idx, last_result: True,
        }

    # ---------- 内部：产出下一步的 assistant 消息 ----------
    def _emit_next_step(self, last_result=None):
        plan = self._pending_plan

        # 若还有工具步骤，且满足推进条件 → 输出一个 tool_use
        while self._plan_step < len(plan["steps"]):
            step_idx = self._plan_step
            name, args = plan["steps"][step_idx]

            # 第一步直接执行；后续步骤要满足 advance_rule（基于上一步结果）
            if step_idx > 0 and not plan["advance_rule"](step_idx, last_result or ""):
                break

            tu = self._tool_use(name, args)
            self._pending_tool_use_id = tu["id"]
            self._plan_step += 1

            msg = {"role": "assistant", "content": [tu]}
            self.conversation_history.append(msg)
            return msg

        # 工具链结束 → 输出最终 text
        msg = {"role": "assistant", "content": [{"type": "text", "text": plan["final_text"]}]}
        self.conversation_history.append(msg)
        self._pending_plan = None
        self._plan_step = 0
        self._pending_tool_use_id = None
        return msg

    # ---------- 对外 API 1：用户输入 ----------
    def process_user_input(self, user_input):
        # 用户消息入历史（Anthropic 允许字符串或块列表，这里用字符串）
        self.conversation_history.append({"role": "user", "content": user_input})

        self._pending_plan = self._plan_for(user_input)
        self._plan_step = 0
        return self._emit_next_step()

    # ---------- 对外 API 2：回填 tool_result 后继续决策 ----------
    def submit_tool_results(self, tool_result_blocks):
        """tool_result_blocks: list[{"type":"tool_result","tool_use_id":...,"content":...}]"""
        # 1. 校验：必须是在等待中的 tool_use
        ids = {b["tool_use_id"] for b in tool_result_blocks if b.get("type") == "tool_result"}
        if self._pending_tool_use_id is None or self._pending_tool_use_id not in ids:
            raise ValueError(
                f"tool_result 与待回填的 tool_use 不匹配：pending={self._pending_tool_use_id}, got={ids}"
            )

        # 2. 作为 user 消息（tool_result 块）入历史
        self.conversation_history.append({"role": "user", "content": tool_result_blocks})

        # 3. 取第一条结果作为「上一步结果」用于推进判断
        last_result = ""
        for b in tool_result_blocks:
            if b.get("type") == "tool_result" and b.get("tool_use_id") == self._pending_tool_use_id:
                c = b.get("content")
                last_result = c if isinstance(c, str) else str(c)
                break

        # 4. 推进到下一步
        return self._emit_next_step(last_result=last_result)


def drive(agent, user_text):
    msg = agent.process_user_input(user_text)
    while True:
        tool_uses = [b for b in msg["content"] if b["type"] == "tool_use"]
        if not tool_uses:
            # 纯文本 → 结束
            return msg
        # 执行本轮的每个 tool_use（严格协议允许一轮多个，这里兼容）
        results = []
        for tu in tool_uses:
            raw = agent.call_function(tu["name"], tu["input"])
            results.append({
                "type": "tool_result",
                "tool_use_id": tu["id"],
                "content": raw,
            })
        msg = agent.submit_tool_results(results)


if __name__ == "__main__":
    a = MockAgent("张三", "330100", ("2025-09-20", "2025-09-25"), (30.2, 120.1))
    final = drive(a, "推荐酒店")
    print(final)
    print("call_log:", a.call_log)
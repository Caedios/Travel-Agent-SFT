"""基于 Anthropic Messages API 的真实 Agent。

接口与 mock.mock_agent.MockAgent 完全一致，因此 drive() / _process_tools_fixed()
以及 convert_data.py 的追问逻辑都无需修改，只需替换导入与实例化。
"""
import os
from typing import Any

from agent.tool import create_tools, ToolFactory
from tools.get_route import resolve_place


class AnthropicAgent:
    """
    与 MockAgent 对齐的接口：
      - process_user_input(text)        -> assistant message dict（content 为 blocks）
      - submit_tool_results(blocks)     -> assistant message dict
      - call_function(name, arguments)  -> 工具结果字符串（由外部猴补丁拦截/去重）
      - conversation_history            -> 完整 Anthropic 消息列表

    system 与 tools 由构造时传入（Anthropic 里 system 是顶层参数，不在 messages 中）。
    """

    def __init__(self, user_name, user_city_id, travel_date_range, start_coordinates,
                 system="", tools=None, model=None, client=None):
        self.user_info = {
            "name": user_name,
            "city_id": user_city_id,
            "travel_date_range": travel_date_range,
            "start_coordinates": start_coordinates,
        }
        self.system = system
        # tools 可以是：已转换的 list[dict] / Tool 对象列表 / JSON 路径
        self.tools = self._normalize_tools(tools)
        self.model = model or os.environ.get("MODEL", "claude-sonnet-4-5")
        self._city_id_cache = {}

        # 依赖注入：测试时传 FakeClient，生产时自动创建真实客户端
        if client is None:
            from anthropic import Anthropic
            api_key = os.environ.get("API_KEY")
            base_url = os.environ.get("BASE_URL")
            if not api_key:
                raise RuntimeError("未设置 ANTHROPIC_API_KEY 环境变量")
            client = Anthropic(api_key=api_key, base_url=base_url)
        self.client = client

        self.conversation_history = []

    @staticmethod
    def _normalize_tools(tools) -> list[dict]:
        if tools is None:
            return []
        if isinstance(tools, (str, bytes)) or hasattr(tools, "__fspath__"):
            # 传的是路径 → 用工厂转 Anthropic 格式
            return create_tools(tools, "anthropic")
        if tools and hasattr(tools[0], "to_anthropic"):
            # 传的是 Tool 对象列表
            return [t.to_anthropic() for t in tools]
        # 已经是 dict 列表
        return list(tools)

    # ---------- 把 SDK 的 content blocks 统一转成 dict ----------
    @staticmethod
    def _blocks_to_dicts(content) -> list[dict]:
        out = []
        for b in content:
            if isinstance(b, dict):
                out.append(b)
            elif hasattr(b, "model_dump"):          # anthropic SDK 的 block 是 pydantic model
                out.append(b.model_dump())
            else:                                   # 兜底：读属性
                out.append({
                    "type": getattr(b, "type", "text"),
                    **({"text": getattr(b, "text", "")} if getattr(b, "type", "text") == "text"
                       else {}),
                })
        return out

    def _call_api(self):
        """带重试的 API 调用：瞬时错误（限流/超时/网关抖动）最多重试 3 次"""
        import time
        last_err = None
        for attempt in range(3):
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    system=self.system,
                    messages=self.conversation_history,
                    tools=self.tools,
                )
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))  # 2s, 4s 退避
        raise last_err

    def _response_to_message(self, response):
        blocks = self._blocks_to_dicts(response.content)
        msg = {"role": "assistant", "content": blocks}
        self.conversation_history.append(msg)
        return msg, getattr(response, "stop_reason", None)

    # ---------- 对外 API 1：用户输入 ----------
    def process_user_input(self, user_input):
        self.conversation_history.append({"role": "user", "content": user_input})
        response = self._call_api()
        msg, _ = self._response_to_message(response)
        return msg

    # ---------- 对外 API 2：回填 tool_result ----------
    def submit_tool_results(self, tool_result_blocks):
        # Anthropic 协议：tool_result 必须作为 user 消息回填
        self.conversation_history.append({"role": "user", "content": tool_result_blocks})
        response = self._call_api()
        msg, _ = self._response_to_message(response)
        return msg

    # ---------- 工具 wrapper 层：参数处理 + 格式化 + 错误兜底 ----------

    def _lookup_city_id(self, city_name: str) -> str | None:
        """和风 GeoAPI 城市名 → LocationID，结果进内存缓存（静态映射，查一次管全程）"""
        if city_name in self._city_id_cache:
            return self._city_id_cache[city_name]
        try:
            import requests
            import os
            host = os.environ.get("QWEATHER_API_HOST", "").rstrip("/")
            key = os.environ.get("QWEATHER_API_KEY")
            resp = requests.get(f"{host}/v2/city/lookup",
                                params={"location": city_name, "number": 1},
                                headers={"X-Query-Key": key}, timeout=5)
            data = resp.json()
            city_id = None
            if data.get("code") == "200" and data.get("location"):
                city_id = data["location"][0]["id"]
            self._city_id_cache[city_name] = city_id   # 失败也缓存，避免反复打无效查询
            return city_id
        except Exception:
            return None

    def _get_weather_info(self, location, start_date, num_days=1):
        try:
            from tools.get_weather import get_weather_by_date_range  # 延迟 import：保证在 load_dotenv 之后

            # 城市 → 和风 LocationID：先查缓存 → 数字直接用 → GeoAPI 动态查 → 兜底用户城市
            city_id = None
            if location and location.isdigit():
                city_id = location
            elif location:
                city_id = self._lookup_city_id(location)  # 类级缓存 + GeoAPI
            if not city_id:
                city_id = self.user_info["city_id"]

            weather_list = get_weather_by_date_range(city_id, start_date, num_days)

            if weather_list:
                text = f"天气信息({location} - {start_date}起{num_days}天):\n"
                for i, w in enumerate(weather_list, 1):
                    text += f"\n第{i}天 ({w['日期']}):\n"
                    text += f"  白天: {w['白天天气']}，夜间: {w['夜间天气']}\n"
                    text += f"  温度: {w['最低温']} ~ {w['最高温']}\n"
                return text
            return f"无法获取{location}在{start_date}起{num_days}天的天气信息"
        except Exception as e:
            return f"天气查询出错: {e}"

    def _query_route(self, start_location, end_location, city_code="110000"):
        try:
            from tools.get_route import geocode, query_routes

            # 起点预处理：坐标串直接用；"当前位置"/地名 → 用户坐标兜底
            if "," in start_location and len(start_location.split(",")) == 2:
                start_coords = start_location
            elif start_location == "当前位置":
                start_coords = self.user_info["start_coordinates"]
            else:
                try:
                    start_coords = resolve_place(
                        start_location, city=city_code,
                        near=self.user_info["start_coordinates"])  # ← 原来是 geocode
                except Exception:
                    start_coords = self.user_info["start_coordinates"]

            routes = query_routes(start_coords, end_location, city_code)

            text = f"从 {start_location} 到 {end_location} 的路线:\n\n"
            for mode, info in routes.items():
                text += f"【{mode}】\n"
                if info:
                    if mode == "步行":
                        text += f"总时间: {info['总时间(分钟)']}分钟\n"
                        text += f"总距离: {info['总距离(米)']}米\n"
                    elif mode == "公交":
                        text += f"总时间: {info['总时间(分钟)']}分钟\n"
                        if info["票价(元)"] != "未知":
                            text += f"票价: {info['票价(元)']}元\n"
                        if info.get("详细路线"):
                            text += "路线: " + " → ".join(info["详细路线"][:3]) + "\n"
                    elif mode == "驾车/打车":
                        text += f"总时间: {info['总时间(分钟)']}分钟\n"
                        text += f"总距离: {info['总距离(米)']}米\n"
                        if str(info.get("过路费(元)", "0")) != "0":
                            text += f"过路费: {info['过路费(元)']}元\n"
                else:
                    text += "暂无路线信息\n"
                text += "\n"
            return text
        except Exception as e:
            return f"路线查询出错: {e}"

    def _llm_complete(self, prompt, system):
        """工具内部的独立 LLM 调用（酒店数据模拟用；不写入 conversation_history）"""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        # 只取 text 块（glm 可能带 thinking 块，这里不需要）
        return "".join(b.text for b in response.content
                       if getattr(b, "type", "") == "text")

    def _recommend_hotels(self, requirements):
        try:
            from tools.get_hotel import get_hotel_recommendations
            hotels = get_hotel_recommendations(requirements, llm=self._llm_complete)
            if hotels:
                text = "根据您的需求，推荐以下酒店:\n\n"
                for i, hotel in enumerate(hotels[:3], 1):
                    text += f"酒店{i}: {hotel['hotel_name']}\n"
                    text += f"位置: {hotel['location']}\n"
                    if hotel.get("price_range"):
                        text += f"价格: {hotel['price_range']}\n"
                    if hotel.get("rating"):
                        text += f"评分: {hotel['rating']}/5\n"
                    if hotel.get("amenities"):
                        text += f"设施: {', '.join(hotel['amenities'][:4])}\n"
                    if hotel.get("distance_to_transport"):
                        text += f"交通: {hotel['distance_to_transport']}\n"
                    text += "\n"
                return text
            return "暂时没有找到符合您需求的酒店推荐"
        except Exception as e:
            return f"酒店推荐出错: {e}"

    def _get_hotel_reviews_func(self, hotel_name):
        try:
            from tools.get_hotel import get_hotel_reviews
            reviews = get_hotel_reviews(hotel_name, llm=self._llm_complete)
            if reviews:
                text = f"{hotel_name}的用户评价:\n\n"
                for i, review in enumerate(reviews[:2], 1):
                    text += f"评价{i}:\n"
                    text += f"评分: {review.get('rating', '未知')}/5\n"
                    text += f"评论: {review.get('review_content', '')}\n\n"
                return text
            return f"暂时没有找到{hotel_name}的用户评价信息"
        except Exception as e:
            return f"酒店评价查询出错: {e}"

    def _search_travel_guide(self, location, search_mode="hybrid"):
        """调用本地 RAG 服务查旅行攻略（rag/rag_api.py，8010 端口常驻）"""
        try:
            import requests
            response = requests.post(
                "http://127.0.0.1:8010/search",
                json={"query": location, "search_type": search_mode, "limit": 3},
                timeout=10,
                # trust_env=False,   # 防系统代理劫持发往 127.0.0.1 的请求
            )
            if response.status_code == 200:
                result = response.json()
                if result.get("results"):
                    return "\n\n".join(r["content"] for r in result["results"]
                                       if r.get("content"))
                return "未找到相关旅行攻略信息"
            return "旅行攻略查询服务暂时不可用"
        except Exception as e:
            return f"旅行攻略查询出错: {e}"

    # ---------- 工具执行层：纯路由（替换原占位实现） ----------
    def call_function(self, function_name, arguments):
        if function_name == "search_travel_guide":
            return self._search_travel_guide(arguments.get("location"), arguments.get("search_mode", "hybrid"))
        elif function_name == "get_weather_info":
            return self._get_weather_info(arguments.get("location"),
                                          arguments.get("start_date"),
                                          arguments.get("num_days", 1))
        elif function_name == "query_route":
            return self._query_route(arguments.get("start_location"),
                                     arguments.get("end_location"),
                                     arguments.get("city_code", "110000"))
        elif function_name == "recommend_hotels":
            return self._recommend_hotels(arguments.get("requirements"))
        elif function_name == "get_hotel_reviews":
            return self._get_hotel_reviews_func(arguments.get("hotel_name"))
        return f"未知函数: {function_name}"



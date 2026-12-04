import pytest

from mock.mock_agent import MockAgent


@pytest.fixture
def agent():
    return MockAgent(
        "张三", "330100",
        ("2025-09-20", "2025-09-25"),
        (30.2, 120.1),
    )

@pytest.fixture
def make_items():
    """返回一个工厂函数，调用时传入条数 n"""
    def _make(n):
        questions = [
            "我想去杭州旅游，帮我制定旅行计划",
            "推荐上海500元的酒店",
            "从故宫到颐和园怎么走",
        ]
        return [
            {
                "用户名字": f"用户{i}",
                "用户所处城市": "101010100",
                "出发日期": "2025-09-20",
                "起点坐标": "116.48,39.99",
                "工作流": 1,
                "用户问题": questions[i % len(questions)],
                "是否追问": "否",
                "追问回答": None,
            }
            for i in range(n)
        ]
    return _make          # ★ 返回的是函数本身，不是数据
import pytest

from mock.mock_agent import MockAgent


@pytest.fixture
def agent():
    return MockAgent(
        "张三", "330100",
        ("2025-09-20", "2025-09-25"),
        (30.2, 120.1),
    )
"""统一 Tool 对象 + 工厂：一份 JSON 数据源，输出 Anthropic / OpenAI 两种格式"""
import json
from pathlib import Path
from typing import Any


"""

from agent.tool import create_tools, ToolFactory

# 一份 JSON，两种输出
anthropic_tools = create_tools("data/tools.json", "anthropic")
openai_tools    = create_tools("data/tools.json", "openai")

# 或直接拿 Tool 对象做别的
tools = ToolFactory.load("data/tools.json")
print(tools[0].name, tools[0].input_schema["required"])

"""


class Tool:
    """内部统一表示：name / description / input_schema"""

    def __init__(self, name: str, description: str, input_schema: dict[str, Any]):
        self.name = name
        self.description = description
        self.input_schema = input_schema

    @classmethod
    def from_dict(cls, data: dict) -> "Tool":
        """从中性 JSON 对象创建；兼容 input_schema 与旧版 parameters 两种键"""
        schema = data.get("input_schema") or data.get("parameters")
        if schema is None:
            raise ValueError(f"工具 {data.get('name')} 缺少 input_schema/parameters")
        return cls(data["name"], data.get("description", ""), schema)

    @classmethod
    def from_openai(cls, data: dict) -> "Tool":
        """从 OpenAI 格式的单条工具定义创建（便于复用旧 all_tools.json）"""
        fn = data["function"]
        return cls(fn["name"], fn["description"], fn["parameters"])

    def to_anthropic(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def to_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class ToolFactory:
    """工厂：加载 JSON → 按目标格式输出"""

    _CONVERTERS = {
        "anthropic": "to_anthropic",
        "openai": "to_openai",
    }

    @classmethod
    def load(cls, source: str | Path) -> list[Tool]:
        """从 JSON 文件加载工具列表"""
        data = json.loads(Path(source).read_text(encoding="utf-8"))
        return [Tool.from_dict(d) for d in data]

    @classmethod
    def create(cls, source: str | Path, target: str = "anthropic") -> list[dict]:
        """加载并转换为目标格式。target: 'anthropic' 或 'openai'"""
        if target not in cls._CONVERTERS:
            raise ValueError(f"未知目标格式 {target!r}，可选：{list(cls._CONVERTERS)}")
        method = cls._CONVERTERS[target]
        return [getattr(tool, method)() for tool in cls.load(source)]


# 便捷函数
def create_tools(source: str | Path, target: str = "anthropic") -> list[dict]:
    return ToolFactory.create(source, target)
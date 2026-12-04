import json
import pytest
from agent.tool import ToolFactory, create_tools



def test_to_anthropic(tools_file):
    tools = create_tools(tools_file, "anthropic")
    assert tools == [{
        "name": "foo", "description": "d",
        "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}},
    }]

def test_to_openai(tools_file):
    tools = create_tools(tools_file, "openai")
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["parameters"] == tools[0]["function"]["parameters"]
    assert "input_schema" not in tools[0]["function"]

def test_bad_target(tools_file):
    with pytest.raises(ValueError):
        create_tools(tools_file, "gemini")

def test_from_openai_compat():
    from agent.tool import Tool
    t = Tool.from_openai({
        "type": "function",
        "function": {"name": "bar", "description": "d2", "parameters": {"type": "object"}},
    })
    assert t.name == "bar" and t.input_schema == {"type": "object"}
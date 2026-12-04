import json

import pytest

@pytest.fixture
def tools_file(tmp_path):
    raw = [{
        "name": "foo", "description": "d",
        "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}},
    }]
    p = tmp_path / "tools.json"
    p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return p
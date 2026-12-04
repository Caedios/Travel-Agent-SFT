import pytest

from dataprep.convert_data import *
# from tests.dataprep.conftest import make_items


def test_patch_restores_method(agent):
    original_func = agent.call_function.__func__   # 记住底层函数对象（稳定）

    with patched_call_function(agent):
        # patch 期间是普通函数 capture，没有 __func__ → getattr 得到 None
        assert getattr(agent.call_function, "__func__", None) is not original_func

    # 恢复后是 bound method，底层函数必须与原来一致
    assert agent.call_function.__func__ is original_func

def test_patch_dedup(agent):
    with patched_call_function(agent) as calls:
        agent.call_function("query_route", {"b": 2, "a": 1})
        agent.call_function("query_route", {"a": 1, "b": 2})   # 参数顺序不同，内容相同
    assert len(calls) == 1                                      # 只执行一次


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_convert_worker_batching(count, tmp_path, make_items):   # ← 加上 make_items
    src = tmp_path / "input.json"
    data = make_items(count)                                      # 现在可调用了
    src.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"

    converter = DatasetConverter(str(src), str(out))
    converter.batch_size = 2
    converter.convert_worker(converter.load_dataset(), 0)

    expected_batches = count // 2
    expected_remainder = count % 2
    assert converter.processed_count == count
    assert converter.current_batch == expected_batches
    assert len(converter.converted_data) == expected_remainder

    files = sorted(out.glob("converted_batch_*.json"))
    assert len(files) == expected_batches
    if expected_batches:
        assert files[0].name == "converted_batch_001.json"

def test_followup_invariants(tmp_path):
    """验证追问逻辑的不变量，不依赖具体消息条数"""
    items = [{
        "用户名字": "王芳", "用户所处城市": "101280101",
        "出发日期": "2025-09-22", "起点坐标": "113.28,23.12",
        "工作流": 1, "用户问题": "我想出去玩，有什么推荐",
        "是否追问": "是", "追问回答": "我想去西安",
    }]
    src = tmp_path / "input.json"
    src.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    converter = DatasetConverter(str(src), str(tmp_path / "out"))
    converter.load_dataset()

    result = converter.convert_single_item(items[0])
    msgs = result["messages"]

    # 1. 追问回答必须作为 user 消息出现（核心不变量）
    user_texts = [m["content"] for m in msgs if m["role"] == "user"]
    assert "我想去西安" in user_texts, "追问回答没有被接入对话"

    # 2. system 存在且含用户信息
    assert "王芳" in result["system"]

    # 3. 协议合法性：role 严格交替
    roles = [m["role"] for m in msgs]
    for r, n in zip(roles, roles[1:]):
        assert r != n, f"出现连续相同 role: {r}"

    # 4. 每个 tool_use 都有对应 tool_result（按 id 配对）
    use_ids = [b["id"] for m in msgs if m["role"] == "assistant"
               for b in m["content"] if b.get("type") == "tool_use"]
    res_ids = [b["tool_use_id"] for m in msgs if m["role"] == "user"
               and isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    assert sorted(use_ids) == sorted(res_ids), "tool_use / tool_result 不配对"

    # 5. 第二轮确实产生了工具调用（说明补充信息后继续了工作流）
    assert len(result["calls"]) >= 1, "追问后没有触发任何工具调用"


def test_convert_dataset_concurrent(tmp_path, make_items):
    """验证并发转换：数据不丢不重，总数正确"""
    count = 37                                  # 用非整除数，覆盖余数分片
    src = tmp_path / "input.json"
    src.write_text(json.dumps(make_items(count), ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"

    converter = DatasetConverter(str(src), str(out))
    converter.batch_size = 10
    converter.convert_dataset(num_threads=4)

    assert converter.processed_count == count

    # 读回所有落盘文件，验证数据不丢不重
    all_data = []
    for f in sorted(out.glob("converted_batch_*.json")):
        all_data.extend(json.loads(f.read_text(encoding="utf-8")))

    assert len(all_data) == count                          # 不丢
    systems = [d["system"] for d in all_data]
    assert len(set(systems)) == count                      # 不重（每条 system 含唯一用户名）
    assert all("messages" in d for d in all_data)          # 格式正确


def _dirty_item():
    return {
        "system": "测试 system",
        "messages": [
            {"role": "user", "content": "安庆怎么玩？"},           # 纯字符串 user，不应被动
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "...", "signature": "xxx"},     # 整块过滤
                    {"type": "text", "text": "我先查一下攻略", "citations": None},   # 剔 citations
                    {"type": "tool_use", "id": "tu_1", "name": "search_travel_guide",
                     "input": {"location": "安庆"}, "extra": "junk"},                # 剔 extra
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1",
                     "content": "攻略内容...", "citations": None},                   # 剔 citations
                ],
            },
            # 只剩 thinking 的 assistant 消息 → 整条丢弃
            {"role": "assistant",
             "content": [{"type": "thinking", "thinking": "...", "signature": "y"}]},
        ],
        "calls": [{"name": "search_travel_guide", "arguments": {}, "result": "..."}],
    }

def test_clean_messages_whitelist(tmp_path):
    """单元层：_clean_messages 的白名单行为"""
    converter = DatasetConverter(str(tmp_path / "in.json"), str(tmp_path / "out"))
    cleaned = converter._clean_messages(_dirty_item()["messages"])

    # 1. 全局不变量：清洗后不存在 thinking 块和 citations 字段
    for m in cleaned:
        if isinstance(m["content"], list):
            for b in m["content"]:
                assert b["type"] != "thinking"
                assert "citations" not in b

    # 2. tool_use 精确等于白名单四字段（多余字段 extra 已剔除）
    tu = [b for m in cleaned for b in m["content"]
          if isinstance(m["content"], list) and b["type"] == "tool_use"]
    assert tu == [{"type": "tool_use", "id": "tu_1",
                   "name": "search_travel_guide", "input": {"location": "安庆"}}]

    # 3. tool_result 精确等于白名单三字段
    tr = [b for m in cleaned for b in m["content"]
          if isinstance(m["content"], list) and b["type"] == "tool_result"]
    assert tr == [{"type": "tool_result", "tool_use_id": "tu_1", "content": "攻略内容..."}]

    # 4. 纯字符串 user 消息原样保留
    assert cleaned[0] == {"role": "user", "content": "安庆怎么玩？"}

    # 5. 只剩 thinking 的 assistant 消息整条消失，role 序列回到干净的三条
    assert [m["role"] for m in cleaned] == ["user", "assistant", "user"]


def test_save_batch_writes_clean_and_drops_calls(tmp_path):
    """集成层：走 save_batch 落盘 → 读回验证"""
    converter = DatasetConverter(str(tmp_path / "in.json"), str(tmp_path / "out"))
    converter.save_batch([_dirty_item()], 1)

    filepath = converter.output_dir / "converted_batch_001.json"
    raw = filepath.read_text(encoding="utf-8")
    saved = json.loads(raw)

    # 落盘条目只有 system + messages（calls 不落盘）
    assert set(saved[0].keys()) == {"system", "messages"}

    # 原始文本层面一个脏词都不该出现——最钝但最可靠的不变量
    for word in ("thinking", "citations", "extra", "junk"):
        assert word not in raw, f"落盘文件里发现了 {word}"


def test_save_batch_keeps_dirty_when_clean_disabled(tmp_path):
    """开关反向分支：clean_message=False 时脏字段原样保留"""
    converter = DatasetConverter(str(tmp_path / "in.json"), str(tmp_path / "out"))
    converter.save_batch([_dirty_item()], 1, clean_message=False)

    raw = (converter.output_dir / "converted_batch_001.json").read_text(encoding="utf-8")
    assert "thinking" in raw
    assert "citations" in raw


def test_failed_items_collected(tmp_path, make_items, monkeypatch):
    """失败的原始条目进 failed_items（异常和返回 None 两种模式都算）"""
    src = tmp_path / "input.json"
    items = make_items(3)
    src.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    converter = DatasetConverter(str(src), str(tmp_path / "out"))

    calls = []
    def fake_convert(item):
        calls.append(item)
        if len(calls) == 2:
            raise RuntimeError("模拟网关错误")          # 模式A：异常
        if item["用户名字"] == "用户2":
            return None                                  # 模式B：内部失败返回 None
        return {"system": "s", "messages": [{"role": "user", "content": "q"}], "calls": []}
    monkeypatch.setattr(converter, "convert_single_item", fake_convert)

    converter.convert_worker(converter.load_dataset(), 0)

    assert converter.processed_count == 3                 # 成功失败都计进度
    assert len(converter.converted_data) == 1
    assert [it["用户名字"] for it in converter.failed_items] == ["用户1", "用户2"] # 两种失败模式都收集到了


def test_failed_items_file_written(tmp_path, make_items, monkeypatch):
    """走完整 convert_dataset，failed_items.json 落在输出目录"""
    src = tmp_path / "input.json"
    items = make_items(2)
    src.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    converter = DatasetConverter(str(src), str(tmp_path / "out"))

    monkeypatch.setattr(converter, "convert_single_item",
                        lambda item: None if item["用户名字"] == "用户1"
                        else {"system": "s", "messages": [], "calls": []})
    converter.convert_dataset(num_threads=1)

    failed = json.loads((tmp_path / "out" / "failed_items.json").read_text(encoding="utf-8"))
    assert len(failed) == 1 and failed[0]["用户名字"] == "用户1"

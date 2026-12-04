import rag.import_travel_guides as imp

MAPPING = {"340800": {"province": "安徽省"}}
FAKE_VEC = [0.1] * 1024


def test_build_record_normal(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "embed", lambda c, t: FAKE_VEC)
    f = tmp_path / "340800_安庆_travel_guide.txt"
    f.write_text("这里是安庆的旅游攻略内容。" * 20, encoding="utf-8")

    record = imp.build_record(f, MAPPING, llm_client=None)   # client 不会被碰到
    assert record["city_name"] == "安庆"
    assert record["embedding"] == FAKE_VEC
    assert record["content"] == "这里是安庆的旅游攻略内容。" * 20


def test_build_record_truncates(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "embed", lambda c, t: FAKE_VEC)
    f = tmp_path / "340800_安庆_travel_guide.txt"
    f.write_text("长" * 10000, encoding="utf-8")
    assert len(imp.build_record(f, MAPPING, None)["content"]) == 8192


def test_build_record_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "embed", lambda c, t: FAKE_VEC)
    f = tmp_path / "340800_安庆_travel_guide.txt"
    f.write_text("   \n  ", encoding="utf-8")
    assert imp.build_record(f, MAPPING, None) is None


def test_build_record_bad_filename_saves_money(tmp_path, monkeypatch):
    """解析失败时 embed 必须一次都不被调（fail-fast 的验证）"""
    called = []
    monkeypatch.setattr(imp, "embed", lambda c, t: called.append(t) or FAKE_VEC)
    f = tmp_path / "乱七八糟.txt"
    f.write_text("内容", encoding="utf-8")
    assert imp.build_record(f, MAPPING, None) is None
    assert called == []


def test_build_record_embed_crash(tmp_path, monkeypatch):
    def boom(c, t):
        raise RuntimeError("网关抖动")
    monkeypatch.setattr(imp, "embed", boom)
    f = tmp_path / "340800_安庆_travel_guide.txt"
    f.write_text("内容", encoding="utf-8")
    assert imp.build_record(f, MAPPING, None) is None

def test_import_all_counts_and_batches(tmp_path):
    """离线全流程：假 build_fn + 真 lite 库放 tmp_path"""
    from pymilvus import MilvusClient
    import rag.import_travel_guides as imp

    files = [f"f{i}.txt" for i in range(120)]

    def fake_build(filepath, mapping, llm):
        if filepath in ("f1.txt", "f2.txt"):
            return None                     # 指定两个失败
        return {"city_code": "340800", "city_name": "安庆",
                "province_name": "安徽省", "content": "内容",
                "embedding": [0.1] * 1024}

    milvus = MilvusClient(uri=str(tmp_path / "t.db"))
    result = imp.import_all(milvus=milvus, files=files,
                            build_fn=fake_build, llm="假client")

    assert result["total"] == 120
    assert result["failed"] == 2
    assert sorted(result["failed_files"]) == ["f1.txt", "f2.txt"]
    # 库里必须恰好是成功的 118 条（攒批切分正确 + 收尾余数插了）
    assert result["row_count"] == result["success"] == 118
"""旅游攻略导入器：txt 语料 → Milvus 向量库（阶段3：单文件→记录）"""
from pathlib import Path

from rag.embedding_client import embed, make_client
from rag.guide_corpus import (CORPUS_DIR, load_city_mapping,
                              parse_travel_guide_filename, list_travel_guide_files)

from util.common import get_root
from pymilvus import MilvusClient, DataType

MAX_CONTENT_LEN = 8192   # embedding 接口的输入上限（原项目同款）


def build_record(filepath, city_mapping, llm_client) -> dict | None:
    """
    一个攻略文件 → 一条完整记录：
    {city_code, city_name, province_name, content, embedding}

    任何一步失败（解析失败 / 文件空 / embedding 挂）→ None。
    失败细节由调用方打印文件路径诊断，导入器自己永不崩溃。
    """
    # 1. 文件名 → 城市元数据（最便宜：纯内存计算，放在最前）
    meta = parse_travel_guide_filename(filepath, city_mapping)
    if meta is None:
        return None

    # 2. 读全文（★ encoding 必须 utf-8：Windows 默认 GBK 读中文必乱）
    try:
        content = Path(filepath).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not content:
        return None

    # 3. 截断（embedding 输入上限）
    content = content[:MAX_CONTENT_LEN]

    # 4. 算向量（最贵：要花钱调 API，放在最后——前面的失败都过滤掉了才轮到它）
    try:
        vector = embed(llm_client, content)

    except Exception:
        return None

    return {**meta, "content": content, "embedding": vector}

def build_collection(milvus: MilvusClient, name: str = "travel_guides") -> None:
    """建正式表：先删后建保证幂等（重跑=全量重建，原项目同款行为）"""
    if milvus.has_collection(name):
        milvus.drop_collection(name)

    schema = milvus.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("city_code", DataType.VARCHAR, max_length=10)
    schema.add_field("city_name", DataType.VARCHAR, max_length=50)
    schema.add_field("province_name", DataType.VARCHAR, max_length=20)
    schema.add_field("content", DataType.VARCHAR, max_length=65535)   # 容得下 8192 字
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1024)

    index_params = milvus.prepare_index_params()
    index_params.add_index(field_name="embedding",
                           index_type="AUTOINDEX", metric_type="IP")
    milvus.create_collection(name, schema=schema, index_params=index_params)

def import_all(milvus=None, files=None, build_fn=build_record, llm=None,
               batch_size=50, workers=10, collection="travel_guides") -> dict:
    """
    批量导入主流程，所有依赖可注入（离线可测）。
    返回 {"total", "success", "failed", "failed_files", "row_count"}
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import Lock

    if milvus is None:
        milvus = MilvusClient(uri=str(get_root() / "rag" / "milvus.db"))
    if files is None:
        files = list_travel_guide_files()
    if llm is None:
        llm = make_client()            # OpenAI 客户端线程安全，共享一个即可
    mapping = load_city_mapping()      # ★ 表只读一次（阶段2的教训）

    build_collection(milvus, collection)

    lock = Lock()
    batch, failed_files, done = [], [], 0

    def flush_batch():
        """把攒的批次插进库（只在持锁时调用，所以 clear 不会和别人打架）"""
        if batch:
            milvus.insert(collection, batch)
            batch.clear()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # submit 的参数从左到右就是 build_fn 的形参表
        futures = {pool.submit(build_fn, f, mapping, llm): f for f in files}
        for future in as_completed(futures):
            filepath = futures[future]
            try:
                record = future.result()
            except Exception:
                record = None          # build_fn 本身不该抛，这里双保险
            with lock:
                done += 1
                if record:
                    batch.append(record)
                    if len(batch) >= batch_size:
                        flush_batch()
                else:
                    failed_files.append(str(filepath))
            if done % 50 == 0:
                print(f"进度 {done}/{len(files)}，累计失败 {len(failed_files)}")

    flush_batch()                       # 收尾：不足一批的余数插完
    milvus.flush(collection)            # 确保落盘

    return {"total": len(files),
            "success": len(files) - len(failed_files),
            "failed": len(failed_files),
            "failed_files": sorted(failed_files),
            "row_count": milvus.get_collection_stats(collection)["row_count"]}

if __name__ == "__main__":
    result = import_all()
    print("\n=== 导入完成 ===")
    for k, v in result.items():
        if k == "failed_files":
            print(f"{k}: {v if len(v) <= 5 else v[:5] + ['...']}")
        else:
            print(f"{k}: {v}")
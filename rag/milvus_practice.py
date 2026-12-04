"""阶段1：Milvus 最小 CRUD —— 建表 → 插入 → 语义检索 闭环（MilvusClient 风格）

把 playground 的三句话（A1/A2/B2）当文档入库，
再用一句全新的查询做向量检索，验证语义排序符合预期。

运行：python -X utf8 -m rag.milvus_practice
"""
from util.common import get_root
get_root()

from openai import OpenAI
from pymilvus import MilvusClient, DataType

import math

from rag.embedding_client import make_client, embed

COLLECTION = "practice_notes"


def build_collection(client_milvus: MilvusClient):
    """建表：先删旧集合保证脚本可重复跑"""
    if client_milvus.has_collection(COLLECTION):
        client_milvus.drop_collection(COLLECTION)

    schema = client_milvus.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("content", DataType.VARCHAR, max_length=1000)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1024)

    index_params = client_milvus.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="AUTOINDEX",       # Lite 模式只支持 FLAT/IPT... 实际会自动落 FLAT
        metric_type="IP",             # 向量已归一化（模长=1）→ IP 恒等于余弦
    )
    client_milvus.create_collection(COLLECTION, schema=schema, index_params=index_params)


def main():
    llm = make_client()

    docs = [
        "杭州西湖是著名的旅游景点",     # A1
        "西湖位于杭州市，是热门景区",   # A2
        "今晚的股票行情怎么样",         # B2
    ]
    query = "西湖景区值得去吗"           # 全新句子，库里没有

    client_milvus = MilvusClient(uri=str(get_root() / "rag" / "milvus.db"))
    build_collection(client_milvus)

    # 1. 每篇文档单独 embed（阶段0 的教训：不能整块嵌）
    vectors = [embed(llm, d) for d in docs]

    # 2. 行式插入！MilvusClient 和 ORM 风格相反——传 dict 列表，按行组织
    client_milvus.insert(COLLECTION, [
        {"content": d, "embedding": v} for d, v in zip(docs, vectors)
    ])

    # 3. 语义检索
    res = client_milvus.search(
        collection_name=COLLECTION,
        data=[embed(llm, query)],     # 嵌套列表：一批查询
        limit=3,
        output_fields=["content"],
        search_params={"metric_type": "IP"},
    )

    print(f"查询: {query!r}")
    print("=== 命中（按分数降序）===")
    for hit in res[0]:
        print(f"{hit['distance']:.4f}  {hit['entity']['content']}")

    # 4. 用完即删，可重复跑
    client_milvus.drop_collection(COLLECTION)
    print("\n练习集合已删除")


if __name__ == "__main__":
    main()
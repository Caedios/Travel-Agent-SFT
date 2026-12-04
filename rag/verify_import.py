"""阶段5：导入后验证 —— 库完整性 + 检索质量三档测试"""
from collections import Counter

from util.common import get_root
get_root()

from pymilvus import MilvusClient
from rag.embedding_client import make_client, embed

milvus = MilvusClient(uri=str(get_root() / "rag" / "milvus.db"))
milvus.load_collection("travel_guides")   # ← 检索前把数据载回内存
COLLECTION = "travel_guides"

# 1. 完整性
print("row_count:", milvus.get_collection_stats(COLLECTION)["row_count"])

# 2. 省份分布抽查（query = 按过滤表达式取字段，和 search 是两回事）
rows = milvus.query(COLLECTION, filter='province_name != ""',
                    output_fields=["province_name"], limit=361)
dist = Counter(r["province_name"] for r in rows)
print(f"覆盖省份: {len(dist)} 个")
print("记录最多的 5 个省:", dist.most_common(5))

# 3. 检索质量：三档难度
client = make_client()

def retrieve(query, limit=3):
    res = milvus.search(COLLECTION, data=[embed(client, query)],
                        limit=limit,
                        output_fields=["city_name", "province_name"],
                        search_params={"metric_type": "IP"})
    print(f"\nquery = {query!r}")
    for h in res[0]:
        print(f"  {h['distance']:.4f}  {h['entity']['province_name']}-{h['entity']['city_name']}")

retrieve("安庆")          # 第一档·精确：城市名原词，必中
retrieve("黄梅戏之乡")     # 第二档·语义：安庆是黄梅戏发源地，考语义泛化
retrieve("想去海边看海")   # 第三档·意图：应召回沿海城市
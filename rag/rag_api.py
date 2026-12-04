"""RAG 服务层：旅行攻略检索 API（Flask，8010 端口）

检索策略（分阶段实现）：
  A. 位置优先：query 字面包含城市名 → city_name 精确过滤（主力路径）
  B. 向量兜底：语义检索（下一阶段补）

运行：python -X utf8 -m rag.rag_api   （常驻服务，Ctrl+C 停）
"""
from flask import Flask, request, jsonify

from util.common import get_root
get_root()

from pymilvus import MilvusClient
from rag.embedding_client import make_client, embed

COLLECTION = "travel_guides"

app = Flask(__name__)
milvus = None
city_names = []      # 启动时缓存全量城市名（静态语料，放心放内存）

llm = None            # embedding 客户端，init_service 里初始化



def init_service():
    """启动执行一次：连库 + load（你刚学的：新进程检索前必须载内存）+ 缓存城市名"""
    global milvus, city_names, llm
    milvus = MilvusClient(uri=str(get_root() / "rag" / "milvus.db"))
    milvus.load_collection(COLLECTION)
    llm = make_client()

    rows = milvus.query(COLLECTION, filter='city_name != ""',
                        output_fields=["city_name"], limit=361)
    city_names = sorted({r["city_name"] for r in rows})
    print(f"服务就绪：{len(city_names)} 个城市，"
          f"{milvus.get_collection_stats(COLLECTION)['row_count']} 条攻略")

def vector_search(query: str, limit: int = 3) -> list[dict]:
    """向量兜底：语义检索（Ollama qwen3-embedding，与导入同模型——第一铁律）"""
    res = milvus.search(
        COLLECTION,
        data=[embed(llm, query)],
        limit=limit,
        output_fields=["city_code", "city_name", "province_name", "content"],
        search_params={"metric_type": "IP"},
    )
    return [{**h["entity"], "score": h["distance"]} for h in res[0]]

def search_by_location(query: str, limit: int = 3) -> list[dict]:
    """位置优先：query 字面包含哪个城市名 → 按该城市精确过滤"""
    matched = [c for c in city_names if c in query]
    if not matched:
        return []
    return milvus.query(
        COLLECTION,
        filter=f'city_name == "{matched[0]}"',   # 城市名来自库内白名单，无注入风险
        output_fields=["city_code", "city_name", "province_name", "content"],
        limit=limit,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "cities": len(city_names)})


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json() or {}
    query = data.get("query", "")
    limit = data.get("limit", 3)
    search_type = data.get("search_type", "hybrid")
    if not query.strip():
        return jsonify({"error": "query 不能为空"}), 400

    if search_type == "vector":
        results, strategy = vector_search(query, limit), "vector"
    else:  # hybrid：位置优先 → 未命中降级向量
        results = search_by_location(query, limit)
        if results:
            strategy = "location"
        else:
            results, strategy = vector_search(query, limit), "vector_fallback"

    return jsonify({"status": "success", "query": query,
                    "strategy": strategy, "results": results})


if __name__ == "__main__":
    init_service()
    app.run(host="127.0.0.1", port=8010, debug=False, threaded=True)
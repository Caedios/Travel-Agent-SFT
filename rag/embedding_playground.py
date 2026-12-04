import math

from rag.embedding_client import make_client, embed

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)




def main():
    SENTENCES = {
        "A1": "杭州西湖是著名的旅游景点",
        "A2": "西湖位于杭州市，是热门景区",
        "B1": "杭州西湖是著名的旅游景点",
        "B2": "今晚的股票行情怎么样",
        "C1": "我想去看西湖",
        "C2": "西湖断桥残雪是西湖十景之一",
    }
    PAIRS = [("A1", "A2", "同义"), ("B1", "B2", "无关"), ("C1", "C2", "相关")]

    client = make_client()

    # 1. 每句【单独】embedding —— 上版的硬伤就是整块文本只嵌一次
    vectors = {label: embed(client, s) for label, s in SENTENCES.items()}

    # 2. 三组配对相似度
    print("=== 余弦相似度 ===")
    for k1, k2, tag in PAIRS:
        print(f"{tag}组 {k1} vs {k2}: {cosine(vectors[k1], vectors[k2]):.4f}")

    # 3. 维度 + 模长（模长≈1 → 向量已归一化 → Milvus 用 IP 度量合法）
    first = vectors["A1"]
    print(f"\n维度: {len(first)}")
    print(f"模长: {math.sqrt(sum(x * x for x in first)):.6f}")


if __name__ == "__main__":
    main()
# rag/milvus_probe.py
from util.common import get_root
get_root()
from pymilvus import connections
connections.connect(uri=str(get_root() / "rag" / "milvus.db"))
print("连接成功")
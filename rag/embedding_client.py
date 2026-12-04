"""embedding 生产客户端：导入器与服务层共用的唯一定义处"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()   # 任何调用方 import 本模块时，.env 已加载


def _api_key():
    key = os.environ.get("OLLAMA_API_KEY")
    if not key:
        raise RuntimeError("未设置 DASHSCOPE_API_KEY（.env）")
    return key


def _api_url():
    return os.environ.get(
        "OLLAMA_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",   # 默认官方，.env 可覆盖
    )


def make_client() -> OpenAI:
    """工厂：一处构造，处处使用"""
    return OpenAI(api_key=_api_key(), base_url=_api_url())


def embed(client, text):
    resp = client.embeddings.create(
        model="qwen3-embedding:0.6b",     # ★ 导入器/服务层三处必须同模型同维度
        input=text,
        dimensions=1024,
        encoding_format="float",
    )
    return resp.data[0].embedding
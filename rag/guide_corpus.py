import json
import os
import os.path
from pathlib import Path

from util.common import get_root
get_root()   # 必须在读环境变量之前（load_dotenv 在它里面）


CORPUS_DIR = get_root() / "data" / "travel_guides" / "travel_guides"
MAPPING_FILE = get_root() / "data" / "travel_guides" / "city_code_mapping.json"


def load_city_mapping() -> dict:
    """读一次映射表：{"110000": {"province": "北京市", ...}, ...}"""
    with open(MAPPING_FILE, encoding="utf-8") as f:
        return json.load(f)["城市编码映射"]


def parse_travel_guide_filename(filepath, city_mapping) -> dict | None:
    """
    '...340800_安庆_travel_guide.txt' →
    {"city_code": "340800", "city_name": "安庆", "province_name": "安徽省"}
    解析失败（格式不对 / 编码不在映射表）→ None
    """
    filename = os.path.basename(filepath)
    stem = filename.replace("_travel_guide.txt", "")   # 先剥固定后缀
    parts = stem.split("_")
    if len(parts) < 2:                                   # 格式不对 → 软失败
        return None
    city_code = parts[0]
    city_name = "_".join(parts[1:])                      # 防名字含下划线

    info = city_mapping.get(city_code)
    if not info:                                         # 编码不在映射表 → 软失败
        return None
    return {
        "city_code": city_code,
        "city_name": city_name,
        "province_name": info["province"],
    }

def list_travel_guide_files() -> list[str]:
    """glob 原仓库的语料目录，返回全部 txt 路径"""
    txt_files = list(Path(CORPUS_DIR).glob("*.txt"))
    return txt_files


if __name__ == "__main__":
    mapping = load_city_mapping()               # ★ 表只读一次，循环外
    txt_files = list_travel_guide_files()
    parsed = [parse_travel_guide_filename(f, mapping) for f in txt_files]
    failed = sum(1 for p in parsed if p is None)

    print(f"语料总数: {len(txt_files)}，解析失败: {failed}")
    print("前 5 个解析结果:")
    for p in parsed[:5]:
        print(" ", p)

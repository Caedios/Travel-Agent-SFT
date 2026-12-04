# tests/rag/test_guide_corpus.py
"""阶段2：文件名解析的单元测试——纯函数，直接喂字符串"""

from rag.guide_corpus import parse_travel_guide_filename

# 小映射表：测试绝不读 700KB 真表（这正是"映射表做成参数"的回报）
MAPPING = {
    "340800": {"province": "安徽省"},
    "110000": {"province": "北京市"},
}


def test_parse_normal():
    """正常文件名 → 三字段字典（精确相等：输出结构就是契约）"""
    assert parse_travel_guide_filename(
        r"D:\any\dir\340800_安庆_travel_guide.txt", MAPPING
    ) == {"city_code": "340800", "city_name": "安庆", "province_name": "安徽省"}


def test_parse_bad_format():
    """格式不对（无下划线分段）→ None 而不是崩"""
    assert parse_travel_guide_filename("乱七八糟.txt", MAPPING) is None


def test_parse_code_not_in_mapping():
    """编码不在映射表 → None（软失败，阶段4会统计这些）"""
    assert parse_travel_guide_filename("999999_亚特兰蒂斯_travel_guide.txt", MAPPING) is None


def test_parse_name_with_underscore():
    assert parse_travel_guide_filename(
        "110000_测试_城市_travel_guide.txt", MAPPING) == {"city_code": "110000", "city_name": "测试_城市", "province_name": "北京市"}
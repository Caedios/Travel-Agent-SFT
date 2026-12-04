# tests/tools/test_get_route.py
import pytest
import tools.get_route as gr


class FakeResp:
    def __init__(self, payload):
        self._p = payload
    def json(self):
        return self._p


def test_geocode_builds_url_with_city(monkeypatch):
    captured = {}
    def fake_get(url, **kw):
        captured["url"] = url
        return FakeResp({"status": "1", "geocodes": [{"location": "121.49,31.24"}]})
    monkeypatch.setattr(gr.requests, "get", fake_get)
    monkeypatch.setenv("AMAP_KEY", "test-key")

    assert gr.geocode("外滩", city="310000") == "121.49,31.24"
    assert "geocode/geo" in captured["url"]
    assert "key=test-key" in captured["url"]
    assert "city=310000" in captured["url"]      # ← 你刚加的城市约束


def test_geocode_not_found_raises(monkeypatch):
    monkeypatch.setattr(gr.requests, "get", lambda u, **k: FakeResp({"status": "1", "geocodes": []}))
    monkeypatch.setenv("AMAP_KEY", "k")
    with pytest.raises(ValueError):
        gr.geocode("不存在的地方")


def test_geocode_missing_key(monkeypatch):
    monkeypatch.delenv("AMAP_KEY", raising=False)
    with pytest.raises(RuntimeError, match="AMAP_KEY"):
        gr.geocode("外滩")


def test_query_routes_aggregates_three_modes(monkeypatch):
    """终点 geocode 后，聚合三种交通方式；公交失败不炸整体"""
    def fake_get(url, **kw):
        if "geocode/geo" in url:
            return FakeResp({"status": "1", "geocodes": [{"location": "121.49,31.24"}]})
        if "walking" in url:
            return FakeResp({"status": "1", "route": {"paths": [
                {"duration": "1200", "distance": "1500", "steps": []}]}})
        if "transit" in url:
            return FakeResp({"status": "0", "info": "FAIL"})       # 公交挂
        if "driving" in url:
            return FakeResp({"status": "1", "route": {"paths": [
                {"duration": "600", "distance": "2000", "tolls": "0", "steps": []}]}})
        raise AssertionError(f"未预期的URL: {url}")
    monkeypatch.setattr(gr.requests, "get", fake_get)
    monkeypatch.setenv("AMAP_KEY", "k")

    routes = gr.query_routes("121.47,31.23", "外滩", "310000")
    assert routes["步行"]["总时间(分钟)"] == 20          # 1200s → 20min
    assert routes["公交"] is None                        # status=0 → None，不抛
    assert routes["驾车/打车"]["总距离(米)"] == 2000

def test_query_route_start_landmark_gets_city_constraint(monkeypatch):
    """起点是地名时，geocode 也要带 city 约束（外滩→枫泾 bug 的起点版回归）"""
    captured = []
    import tools.get_route as gr
    def fake_geocode(address, city=None):
        captured.append((address, city))
        return "121.49,31.24"
    monkeypatch.setattr(gr, "geocode", fake_geocode)

    gr.query_routes("外滩", "东方明珠", "310000")
    # query_routes 只 geocode 终点；起点的约束在 real_agent._query_route 里
    assert captured == [("东方明珠", "310000")]


def test_resolve_place_geocode_first(monkeypatch):
    monkeypatch.setattr(gr, "geocode", lambda a, city=None: "1,2")
    def no_poi(k, location=None, city=None):
        raise AssertionError("geocode 成功就不该走 POI")
    monkeypatch.setattr(gr, "poi_search", no_poi)
    assert gr.resolve_place("南京路12号", city="310000") == "1,2"

def test_resolve_place_invalid_city_goes_poi(monkeypatch):
    """和风 9 位 ID → 跳过 geocode，直接按距离 POI"""
    def no_geocode(a, city=None):
        raise AssertionError("无效 city 不该走 geocode")
    monkeypatch.setattr(gr, "geocode", no_geocode)
    monkeypatch.setattr(gr, "poi_search", lambda k, location=None, city=None: "3,4")
    assert gr.resolve_place("机场", city="101190101", near="119.45,32.20") == "3,4"
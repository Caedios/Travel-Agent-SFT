# tests/tools/test_get_weather.py
import tools.get_weather as gw


class FakeResp:
    def __init__(self, payload):
        self._p = payload
    def json(self):
        return self._p


def _daily(*dates):
    return [{"fxDate": d, "sunrise": "06:00", "sunset": "18:00",
             "textDay": "晴", "textNight": "多云",
             "tempMax": "10", "tempMin": "2"} for d in dates]


def test_range_filters_target_dates(monkeypatch):
    captured = {}
    def fake_get(url, params=None, **kw):
        captured["url"], captured["params"] = url, params
        return FakeResp({"daily": _daily("2026-12-01", "2026-12-02", "2026-12-03")})
    monkeypatch.setattr(gw.requests, "get", fake_get)
    monkeypatch.setenv("QWEATHER_API_HOST", "https://fake.api")
    monkeypatch.setenv("QWEATHER_API_KEY", "k")

    result = gw.get_weather_by_date_range("101020100", "2026-12-02", 2)
    assert [w["日期"] for w in result] == ["2026-12-02", "2026-12-03"]   # 只要目标两天
    assert "v7/weather/30d" in captured["url"]
    assert captured["params"]["location"] == "101020100"


def test_no_daily_returns_empty(monkeypatch):
    monkeypatch.setattr(gw.requests, "get",
                        lambda u, params=None, **k: FakeResp({"code": "401", "error": "key无效"}))
    monkeypatch.setenv("QWEATHER_API_HOST", "https://fake.api")
    monkeypatch.setenv("QWEATHER_API_KEY", "bad")
    assert gw.get_weather_by_date_range("101020100", "2026-12-02", 1) == []


def test_missing_env_raises(monkeypatch):
    monkeypatch.delenv("QWEATHER_API_HOST", raising=False)
    monkeypatch.delenv("QWEATHER_API_KEY", raising=False)
    import pytest
    with pytest.raises(RuntimeError, match="QWEATHER"):
        gw.get_weather_by_date_range("101020100", "2026-12-02", 1)
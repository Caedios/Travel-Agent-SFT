import tools.get_hotel as gh

def test_recommend_parses_json_wrapped_in_markdown():
    llm = lambda u, s: f"好的：\n```json\n[{{\"hotel_name\": \"X酒店\", \"location\": \"市中心\"}}]\n```"
    hotels = gh.get_hotel_recommendations("成都豪华酒店", llm=llm)
    assert hotels == [{"hotel_name": "X酒店", "location": "市中心"}]

def test_recommend_fallback_on_bad_json():
    llm = lambda u, s: "完全不是JSON"
    assert gh.get_hotel_recommendations("成都", llm=llm) == gh._generate_fallback_hotels("成都")

def test_recommend_fallback_on_llm_crash():
    def llm(u, s):
        raise RuntimeError("网关挂了")
    assert gh.get_hotel_recommendations("成都", llm=llm)  # 后备非空，轨迹不中断
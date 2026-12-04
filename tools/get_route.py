import os

import requests

def _amap_key():
    key = os.environ.get("AMAP_KEY")
    if not key:
        raise RuntimeError("未设置 AMAP_KEY（高德开放平台 key）")
    return key

def geocode(address, city=None):
    """通过地名获取经纬度；city 可传 adcode 约束搜索范围，避免同名地点歧义"""
    url = f"https://restapi.amap.com/v3/geocode/geo?address={address}&key={_amap_key()}"
    if city:
        url += f"&city={city}"
    resp = requests.get(url).json()
    if resp["status"] == "1" and resp["geocodes"]:
        return resp["geocodes"][0]["location"]  # "lng,lat"
    else:
        raise ValueError(f"无法找到地址: {address}")

def get_walking(origin, destination):
    url = f"https://restapi.amap.com/v3/direction/walking?origin={origin}&destination={destination}&key={_amap_key()}"
    resp = requests.get(url).json()
    if resp["status"] == "1" and resp["route"]["paths"]:
        path = resp["route"]["paths"][0]
        steps = [s["instruction"] for s in path["steps"]]
        return {
            "总时间(分钟)": int(path["duration"]) // 60,
            "总距离(米)": int(path["distance"]),
            # "详细路线": steps
        }
    return None

def get_transit(origin, destination, city_code):
    url = f"https://restapi.amap.com/v3/direction/transit/integrated?origin={origin}&destination={destination}&city={city_code}&key={_amap_key()}"
    resp = requests.get(url).json()
    if resp["status"] == "1" and resp["route"]["transits"]:
        transit = resp["route"]["transits"][0]
        segments = []
        for seg in transit["segments"]:
            # 公交段
            if "bus" in seg and seg["bus"].get("buslines"):
                buslines = seg["bus"]["buslines"]
                if buslines:  # 确保不是空
                    busline = buslines[0]
                    segments.append(
                        f"乘坐 {busline['name']} "
                        f"({busline['departure_stop']['name']} 上车 → {busline['arrival_stop']['name']} 下车)"
                    )
            # 步行段（兼容 dict / list）
            if "walking" in seg and isinstance(seg["walking"], dict):
                if "distance" in seg["walking"]:
                    segments.append(f"步行 {seg['walking']['distance']} 米")

        return {
            "总时间(分钟)": int(transit["duration"]) // 60,
            "票价(元)": transit.get("cost", "未知"),
            "详细路线": segments
        }
    return None



def get_driving(origin, destination):
    url = f"https://restapi.amap.com/v3/direction/driving?origin={origin}&destination={destination}&extensions=all&key={_amap_key()}"
    resp = requests.get(url).json()
    if resp["status"] == "1" and resp["route"]["paths"]:
        path = resp["route"]["paths"][0]
        steps = [s["instruction"] for s in path["steps"]]
        return {
            "总时间(分钟)": int(path["duration"]) // 60,
            "总距离(米)": int(path["distance"]),
            "过路费(元)": path.get("tolls", "0"),
            # "详细路线": steps
        }
    return None

def query_routes(start_coords, end_place, city_code="110000"):
    destination = resolve_place(end_place, city=city_code, near=start_coords)
    # destination = geocode(end_place, city=city_code)
    # destination = geocode(end_place)

    result = {
        "步行": get_walking(start_coords, destination),
        "公交": get_transit(start_coords, destination, city_code),
        "驾车/打车": get_driving(start_coords, destination)
    }
    return result


def _valid_amap_city(city):
    """高德 city 参数只认 6 位 adcode；和风 9 位 ID 不认识 → None（放弃城市约束）"""
    if city and str(city).isdigit() and len(str(city)) == 6:
        return city
    return None

def poi_search(keyword, location=None, city=None):
    """POI 搜索：适合地标/类别词（外滩、机场、火车站）。
    location 传起点坐标 → 结果按距离排序，避免跨城歧义"""
    url = f"https://restapi.amap.com/v3/place/text?keywords={keyword}&key={_amap_key()}"
    if _valid_amap_city(city):
        url += f"&city={_valid_amap_city(city)}"
    if location:
        url += f"&location={location}"
    resp = requests.get(url).json()
    if resp.get("status") == "1" and resp.get("pois"):
        return resp["pois"][0]["location"]
    raise ValueError(f"无法找到地点: {keyword}")

def resolve_place(place, city=None, near=None):
    """地名 → 坐标：city 合法先按地址 geocode，失败回退 POI；city 非法直接 POI（按起点距离）"""
    valid_city = _valid_amap_city(city)
    if valid_city:
        try:
            return geocode(place, city=valid_city)
        except ValueError:
            pass
    return poi_search(place, location=near)

# 使用示例
if __name__ == "__main__":
    start = "116.481028,39.989643"   # 起点经纬度（望京SOHO）
    end = "天坛"
    routes = query_routes(start, end, city_code="110000")

    for mode, info in routes.items():
        print(f"\n【{mode}】")
        if info:
            for k, v in info.items():
                print(f"{k}: {v}")
        else:
            print("未查询到结果")

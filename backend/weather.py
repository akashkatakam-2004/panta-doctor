import requests

WEATHER_CODE_TE = {
    0: "\u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c2e\u0c48\u0c28 \u0c06\u0c15\u0c3e\u0c36\u0c02",
    1: "\u0c0e\u0c15\u0c4d\u0c15\u0c41\u0c35\u0c17\u0c3e \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e",
    2: "\u0c15\u0c4a\u0c02\u0c24 \u0c2e\u0c47\u0c18\u0c3e\u0c35\u0c43\u0c24\u0c02",
    3: "\u0c2e\u0c47\u0c18\u0c3e\u0c35\u0c43\u0c24\u0c02",
    45: "\u0c2a\u0c4a\u0c17\u0c2e\u0c02\u0c1a\u0c41",
    48: "\u0c2a\u0c4a\u0c17\u0c2e\u0c02\u0c1a\u0c41",
    51: "\u0c24\u0c47\u0c32\u0c3f\u0c15\u0c2a\u0c3e\u0c1f\u0c3f \u0c1c\u0c32\u0c4d\u0c32\u0c41\u0c32\u0c41",
    53: "\u0c1c\u0c32\u0c4d\u0c32\u0c41\u0c32\u0c41",
    55: "\u0c2d\u0c3e\u0c30\u0c40 \u0c1c\u0c32\u0c4d\u0c32\u0c41\u0c32\u0c41",
    61: "\u0c24\u0c47\u0c32\u0c3f\u0c15\u0c2a\u0c3e\u0c1f\u0c3f \u0c35\u0c30\u0c4d\u0c37\u0c02",
    63: "\u0c35\u0c30\u0c4d\u0c37\u0c02",
    65: "\u0c2d\u0c3e\u0c30\u0c40 \u0c35\u0c30\u0c4d\u0c37\u0c02",
    80: "\u0c35\u0c30\u0c4d\u0c37\u0c2a\u0c41 \u0c1c\u0c32\u0c4d\u0c32\u0c41\u0c32\u0c41",
    81: "\u0c35\u0c30\u0c4d\u0c37\u0c2a\u0c41 \u0c1c\u0c32\u0c4d\u0c32\u0c41\u0c32\u0c41",
    82: "\u0c2d\u0c3e\u0c30\u0c40 \u0c35\u0c30\u0c4d\u0c37\u0c02",
    95: "\u0c09\u0c30\u0c41\u0c2e\u0c41\u0c32\u0c41 \u0c2e\u0c46\u0c30\u0c41\u0c2a\u0c41\u0c32\u0c41",
}
WEATHER_CODE_EN = {
    0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",45:"Fog",48:"Rime fog",
    51:"Light drizzle",53:"Drizzle",55:"Dense drizzle",61:"Slight rain",63:"Moderate rain",
    65:"Heavy rain",80:"Rain showers",81:"Rain showers",82:"Violent rain showers",95:"Thunderstorm"
}
ATTRIBUTION = "Weather data by Open-Meteo.com"

def get_weather(lat: float, lon: float):
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                    "daily": "precipitation_probability_max,precipitation_sum,weather_code,temperature_2m_max",
                    "hourly": "precipitation_probability,precipitation",
                    "forecast_days": 7, "timezone": "auto"},
            timeout=8)
        r.raise_for_status()
        j = r.json()
        cur = j.get("current", {})
        code = int(cur.get("weather_code", -1))
        temp = cur.get("temperature_2m")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        cond_en = WEATHER_CODE_EN.get(code, "Weather")
        cond_te = WEATHER_CODE_TE.get(code, "\u0c35\u0c3e\u0c24\u0c3e\u0c35\u0c30\u0c23 \u0c38\u0c2e\u0c3e\u0c1a\u0c3e\u0c30\u0c02")
        summary_te = f"\u0c07\u0c2a\u0c4d\u0c2a\u0c41\u0c21\u0c41 {temp}\u00b0C, {cond_te}. \u0c24\u0c47\u0c2e {hum}%, \u0c17\u0c3e\u0c32\u0c3f \u0c35\u0c47\u0c17\u0c02 {wind} \u0c15\u0c3f.\u0c2e\u0c40/\u0c17\u0c02."
        summary_en = f"Now {temp}\u00b0C, {cond_en}. Humidity {hum}%, wind speed {wind} km/h."
        daily = j.get("daily", {})
        days = []
        for i, date in enumerate(daily.get("time", [])):
            def daily_value(key):
                values = daily.get(key, [])
                return values[i] if i < len(values) else None
            days.append({"date": date, "rain_chance": daily_value("precipitation_probability_max"),
                         "rain_mm": daily_value("precipitation_sum"), "temp_max_c": daily_value("temperature_2m_max")})
        hourly = j.get("hourly", {})
        hours = []
        current_hour = str(cur.get("time", ""))[:13]
        for i, time in enumerate(hourly.get("time", [])):
            if time[:13] < current_hour:
                continue
            def hourly_value(key):
                values = hourly.get(key, [])
                return values[i] if i < len(values) else None
            hours.append({"time": time, "rain_chance": hourly_value("precipitation_probability"),
                          "rain_mm": hourly_value("precipitation")})
            if len(hours) == 12:
                break
        return {"ok": True, "daily": days, "hourly": hours, "timezone": j.get("timezone"),
                "updated_at": cur.get("time"), "temp_c": temp, "humidity": hum, "wind_kmh": wind,
                "condition_en": cond_en, "condition_te": cond_te,
                "summary_te": summary_te, "summary_en": summary_en,
                "attribution": ATTRIBUTION}
    except Exception as e:
        return {"ok": False, "error": str(e), "attribution": ATTRIBUTION}

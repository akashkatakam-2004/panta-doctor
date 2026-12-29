from fastapi.testclient import TestClient
from backend.app import app

def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json()["ok"]

def test_weather_attribution():
    with TestClient(app) as client:
        response = client.get("/weather", params={"lat":16.5,"lon":80.6})
        assert response.status_code == 200
        assert response.json()["attribution"] == "Weather data by Open-Meteo.com"

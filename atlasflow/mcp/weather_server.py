from typing import Any

import requests
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("AtlasFlow Open-Meteo Weather")
TIMEOUT_SECONDS = 15


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


@mcp.tool()
def weather_snapshot(destination: str) -> dict[str, Any]:
    """Return current conditions and a five-day forecast for a destination."""
    destination = destination.strip()
    if not destination:
        raise ValueError("destination cannot be empty")

    geocode = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": destination, "count": 1, "language": "en", "format": "json"},
    )
    matches = geocode.get("results", [])
    if not matches:
        raise ValueError(f"Could not locate destination: {destination}")

    place = matches[0]
    forecast = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,precipitation,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 5,
        },
    )

    daily = forecast.get("daily", {})
    days = []
    for index, date in enumerate(daily.get("time", [])):
        days.append(
            {
                "date": date,
                "min_c": daily.get("temperature_2m_min", [])[index],
                "max_c": daily.get("temperature_2m_max", [])[index],
                "rain_probability": daily.get(
                    "precipitation_probability_max", []
                )[index],
            }
        )

    return {
        "place": {
            "name": place.get("name"),
            "country": place.get("country"),
            "timezone": forecast.get("timezone"),
        },
        "current": forecast.get("current", {}),
        "forecast": days,
        "source": "Open-Meteo",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")


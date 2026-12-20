import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from atlasflow.agents import _transport_search, _weather_research, classify_and_route
from atlasflow.config import defaults, override
from atlasflow.workflow import _merge_verified_weather


class TransportResearchTests(TestCase):
    def test_explicit_train_request_is_routed_to_train(self):
        decision = {"allowed": True, "specialists": ["knowledge"],
                    "profile": {"destination": "Lucknow"}}
        with patch("atlasflow.agents.complete_json", return_value=decision):
            routed = classify_and_route("Take a train from Dehri-on-Sone to Lucknow")
        self.assertIn("train", routed.specialists)
        self.assertIn("weather", routed.specialists)

    def test_weather_details_are_dated_and_bounded(self):
        payload = [{"type": "text", "text": json.dumps({
            "place": {"name": "Lucknow", "country": "India", "timezone": "Asia/Kolkata"},
            "current": {"time": "2026-12-21T01:00", "temperature_2m": 12,
                        "apparent_temperature": 11, "precipitation": 0, "wind_speed_10m": 3},
            "forecast": [{"date": "2026-12-21", "min_c": 10, "max_c": 22,
                          "rain_probability": 5}] * 6,
        })}]
        with patch("atlasflow.agents.call_tool", new_callable=AsyncMock, return_value=payload):
            result = _weather_research("Lucknow trip", {"destination": "Lucknow"})
        self.assertIn("Current conditions at 2026-12-21T01:00", result)
        self.assertIn("next five days only", result)
        self.assertEqual(result.count("rain probability"), 5)

    def test_verified_weather_replaces_false_model_claim(self):
        draft = ("# Trip Summary\nLucknow\n\n## Weather and Packing\n"
                 "Live weather data: Not available.\n\n## Day-by-Day Itinerary\nDay 1")
        result = _merge_verified_weather(draft, "Open-Meteo for Lucknow: 12°C today.")
        self.assertNotIn("Not available", result)
        self.assertIn("Open-Meteo for Lucknow: 12°C", result)
        self.assertIn("## Day-by-Day Itinerary", result)

    def test_tavily_transport_results_are_bounded_and_sourced(self):
        payload = [{"type": "text", "text": json.dumps({"results": [
            {"title": "Rail operator", "url": "https://example.org/route", "content": "Route information"},
            {"title": "Unsafe link", "url": "http://example.org/route", "content": "Ignore"},
        ]})}]
        token = override.set(replace(defaults(), tavily_api_key="test-key"))
        try:
            with patch("atlasflow.agents.call_tool", new_callable=AsyncMock, return_value=payload) as call:
                result = _transport_search("train railway", "Take a train", {
                    "origin": "Dehri-on-Sone", "destination": "Lucknow"})
            self.assertIn("https://example.org/route", result)
            self.assertNotIn("http://example.org/route", result)
            self.assertIn("not a live booking", result)
            self.assertIn("Dehri-on-Sone", call.call_args.args[2]["query"])
        finally:
            override.reset(token)

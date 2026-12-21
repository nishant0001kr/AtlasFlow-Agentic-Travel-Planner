import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from atlasflow.mcp import client
from atlasflow.workflow import _draft_issues, create_plan, review_plan


def reply(content):
    return SimpleNamespace(content=content, usage_metadata={"input_tokens": 20, "output_tokens": 10})


class ReviewTests(unittest.TestCase):
    @patch.dict("os.environ", {"ATLASFLOW_LANGSMITH": "0"})
    @patch("atlasflow.llm.get_llm")
    def test_review_cycle(self, model):
        full_draft = """# Trip Summary
Trip.
## Transport Options
Check operator.
## Hotel Suggestions
Check availability.
## Weather and Packing
No live forecast.
## Day-by-Day Itinerary
### Day 1
Flexible plan.
## Estimated Budget
| Category | Estimate | Notes |
|---|---:|---|
| Transport | 100 | estimate |
| Hotel | 100 | estimate |
| Total | 200 | verify |
## Travel Checklist
Verify documents.
## Final Recommendations
Confirm bookings."""
        model.return_value.invoke.side_effect = [
            reply('{"specialists":["budget"]}'), reply("estimate"), reply(full_draft), reply("revision")
        ]
        draft = create_plan("Private trip request")
        self.assertEqual(draft["llm_calls"], 3)
        trace = draft["trace"]
        self.assertNotIn("Private trip request", json.dumps(trace))
        self.assertEqual(sum(e.get("input_tokens", 0) for e in trace["events"]), 60)
        thread = draft["thread_id"]
        revised = review_plan(thread, False, "less expensive")
        self.assertTrue(revised["requires_review"])
        self.assertEqual(revised["answer"], "revision")
        final = review_plan(thread, True, "")
        self.assertEqual(final["answer"], revised["answer"])
        self.assertFalse(final["requires_review"])
        self.assertEqual(final["llm_calls"], 0)
        with self.assertRaises(ValueError):
            review_plan(thread, True, "")

    def test_plan_completeness_detects_cut_off_budget(self):
        draft = "# Trip Summary\nTrip\n## Estimated Budget\n## Est"
        issues = _draft_issues(draft, {"duration": "3 days"})
        self.assertIn("Missing section: Final Recommendations", issues)
        self.assertIn("Estimated Budget needs a category table", issues)
        self.assertIn("Include Day 1 through Day 3", issues)

    @patch.dict("os.environ", {"ATLASFLOW_LANGSMITH": "1", "LANGSMITH_API_KEY": "mock"})
    @patch("atlasflow.telemetry._publish")
    def test_export_failure_does_not_break_guardrail(self, publish):
        publish.side_effect = RuntimeError()
        with self.assertLogs("atlasflow.telemetry"):
            data = create_plan("   ")
        publish.assert_called_once_with(data["trace"])
        self.assertEqual(data["llm_calls"], 0)
        self.assertFalse(data["guardrail"]["allowed"])


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        client._weather.clear()
        self.addCleanup(client._weather.clear)

    async def test_denied(self):
        with self.assertRaises(ValueError):
            await client.call_tool("weather", "other", {})

    @patch("atlasflow.mcp.client._invoke")
    async def test_weather_expiry(self, invoke):
        invoke.side_effect = ["sun", "rain"]
        async def lookup(city):
            return await client.call_tool("weather", "weather_snapshot", {"destination": city})
        with patch("atlasflow.mcp.client.monotonic", side_effect=[1, 2, 602, 603]):
            self.assertEqual(await lookup("Delhi"), "sun")
            self.assertEqual(await lookup("delhi"), "sun")
            self.assertEqual(await lookup("Delhi"), "rain")
        self.assertEqual(invoke.await_count, 2)

    @patch("atlasflow.mcp.client.TIMEOUT_SECONDS", 0.01)
    async def test_timeout(self):
        async def slow(*args):
            await asyncio.sleep(2)
        with patch("atlasflow.mcp.client._invoke", slow):
            with self.assertRaises(asyncio.TimeoutError):
                await client.call_tool("weather", "weather_snapshot", {"destination": "Delhi"})
        self.assertFalse(client._weather)

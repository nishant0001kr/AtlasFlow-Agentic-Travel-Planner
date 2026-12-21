import json
from unittest import TestCase
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from atlasflow.api import app
from atlasflow.llm import read_stream
from time import perf_counter


class StreamTests(TestCase):
    def test_partial_stream_rejected(self):
        response = Mock()
        response.iter_lines.return_value = [b'data: {"choices":[{"delta":{"content":"partial"}}]}']
        with self.assertRaises(RuntimeError):
            read_stream(response, perf_counter())
        response.close.assert_called_once()

    @patch("atlasflow.workflow._draft_issues", return_value=[])
    @patch("atlasflow.llm.requests.Session.post")
    def test_stream_and_approval(self, post, _issues):
        headers = {"X-Provider":"openai", "Authorization":"Bearer dummy-key"}
        route = Mock(status_code=200)
        route.json.return_value = {"choices":[{"message":{"content":'{"allowed":true,"specialists":[]}'}}]}
        stream = Mock(status_code=200)
        stream.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Trip "}}]}',
            b'data: {"choices":[{"delta":{"content":"draft"}}]}',
            b'data: {"choices":[],"usage":{"completion_tokens":3}}',
            b'data: [DONE]']
        post.side_effect = [route, stream]
        with TestClient(app) as client:
            response = client.post("/api/plans/stream", headers=headers, json={"message":"Kyoto"})
            self.assertNotIn("dummy-key", response.text)
            events = [json.loads(line) for line in response.text.splitlines() if line]
            self.assertEqual([e["data"] for e in events if e["type"]=="delta"], ["Trip ", "draft"])
            self.assertEqual(events[-1]["type"], "result")
            data = events[-1]["data"]
            self.assertEqual(data["draft"], "Trip draft")
            self.assertTrue(any("first_delta_ms" in e for e in data["trace"]["events"]))
            review = client.post("/api/plans/"+data["thread_id"]+"/review/stream",
                                 headers=headers, json={"approved":True})
            self.assertEqual(json.loads(review.text.splitlines()[-1])["data"]["answer"], "Trip draft")
            metrics = client.get("/metrics").text
            self.assertIn("atlasflow_first_delta_seconds_count", metrics)
            self.assertNotIn("dummy-key", metrics)
            self.assertNotIn("Trip draft", metrics)

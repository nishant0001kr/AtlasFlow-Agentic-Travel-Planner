from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from atlasflow.api import app
from atlasflow.config import defaults, get_settings
from atlasflow.mcp.client import _servers
from atlasflow.telemetry import observe


class OptionalKeys(TestCase):
    @patch("atlasflow.telemetry.Client")
    def test_precedence_and_cleanup(self, client):
        host = [uuid4().hex for _ in range(3)]
        visitor = [uuid4().hex for _ in range(3)]
        settings = replace(defaults(), groq_api_key=host[0], tavily_api_key=host[1])
        seen = []

        @observe
        def inspect_route(message):
            search = _servers().get("search", {})
            self.assertNotIn("?", search.get("url", ""))
            seen.append((get_settings().groq_api_key, search.get("headers", {}).get("Authorization")))
            return {"status": "complete"}

        env = {"ATLASFLOW_HOST_MODELS":"1", "ATLASFLOW_LANGSMITH":"1", "LANGSMITH_API_KEY":host[2]}
        with patch.dict("os.environ", env), patch("atlasflow.api.defaults", return_value=settings), \
                patch("atlasflow.api.create_plan", inspect_route), TestClient(app) as api, \
                self.assertLogs("atlasflow.activity") as logs:
            for extra in [
                {"Authorization":"Bearer "+visitor[0], "X-Tavily-Key":visitor[1], "X-LangSmith-Key":visitor[2]},
                {"X-Tavily-Key":visitor[1]}, {}
            ]:
                r = api.post("/api/plans/stream", json={"message":"Kyoto"}, headers={"X-Provider":"groq", **extra})
                self.assertEqual(r.status_code, 200)
                for key in host + visitor:
                    self.assertNotIn(key, r.text + repr(logs.output) + repr(client.return_value.create_run.call_args))
            self.assertEqual(seen, [(visitor[0], "Bearer "+visitor[1]),
                                    (host[0], "Bearer "+visitor[1]), (host[0], "Bearer "+host[1])])
            self.assertEqual([c.kwargs["api_key"] for c in client.call_args_list], [visitor[2],host[2],host[2]])
            self.assertEqual(client.return_value.close.call_count, 3)

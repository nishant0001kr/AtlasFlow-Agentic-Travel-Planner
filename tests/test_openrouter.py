from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from atlasflow.api import app
from atlasflow.config import defaults, get_settings
from atlasflow.llm import ENDPOINTS, Gateway


class OpenRouterTests(TestCase):
    @patch("atlasflow.llm.requests.Session.post")
    def test_gateway_uses_openrouter_endpoint_and_key(self, post):
        post.return_value = Mock(status_code=200, **{
            "json.return_value": {"choices": [{"message": {"content": "{}"}}]}
        })
        gateway = Gateway(replace(defaults(), provider="openrouter",
                                  openrouter_api_key="visitor-key", openrouter_model="openrouter/free"))
        self.assertEqual(gateway.invoke([], json_mode=True).content, "{}")
        self.assertEqual(post.call_args.args[0], ENDPOINTS["openrouter"])
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer visitor-key"})

    @patch.dict("os.environ", {"ATLASFLOW_HOST_MODELS": "1"})
    def test_visitor_key_overrides_server_key(self):
        settings = replace(defaults(), openrouter_api_key="server-key")
        observed = []

        def inspect(message):
            observed.append((get_settings().route, get_settings().openrouter_api_key))
            return {"status": "complete"}

        with patch("atlasflow.api.defaults", return_value=settings), \
                patch("atlasflow.api.create_plan", side_effect=inspect), TestClient(app) as client:
            result = client.post("/api/plans", headers={"X-Provider": "openrouter",
                                 "X-Model": "openrouter/free", "Authorization": "Bearer visitor-key"},
                                 json={"message": "Kyoto"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(observed, [({"provider": "openrouter", "model": "openrouter/free"}, "visitor-key")])
            activity = client.get("/api/activity/" + result.headers["X-Run-ID"]).json()
            self.assertTrue(any(row.get("step") == "credential source" and row.get("llm") == "visitor"
                                for row in activity))

    @patch.dict("os.environ", {"ATLASFLOW_HOST_MODELS": "0"})
    def test_custom_model_is_scoped_to_cloud_provider(self):
        observed = []

        def inspect(message):
            observed.append(get_settings().route)
            return {"status": "complete"}

        with patch("atlasflow.api.create_plan", side_effect=inspect), TestClient(app) as client:
            headers = {"X-Provider": "openrouter", "X-Model": "vendor/new-model:free",
                       "Authorization": "Bearer visitor-key"}
            self.assertEqual(client.post("/api/plans", headers=headers,
                                         json={"message": "Kyoto"}).status_code, 200)
            self.assertEqual(observed, [{"provider": "openrouter", "model": "vendor/new-model:free"}])
            for bad in ("../../bad model", "bad model", "x" * 129):
                response = client.post("/api/plans", headers={**headers, "X-Model": bad},
                                       json={"message": "Kyoto"})
                self.assertEqual(response.status_code, 400)
            self.assertEqual(client.post("/api/plans", headers={"X-Provider": "demo",
                                                       "X-Model": "vendor/new-model:free"},
                                         json={"message": "Kyoto"}).status_code, 400)

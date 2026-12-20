from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from atlasflow.config import Settings
from atlasflow.llm import ENDPOINTS, Gateway


class GatewayRouting(TestCase):
    @patch("atlasflow.llm.requests.Session.post")
    def test_auto_and_local_override(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 5}
        }
        for g, o, mode, provider, key in [
            ("g", "o", "auto", "groq", "g"),
            ("", "o", "auto", "openai", "o"),
            ("", "", "auto", "ollama", ""),
            ("g", "o", "ollama", "ollama", ""),
        ]:
            gateway = Gateway(Settings(g, "model", "", Path("."), mode, o))
            result = gateway.invoke([], json_mode=True)
            self.assertEqual(result.usage_metadata["input_tokens"], 5)
            self.assertEqual(post.call_args.args[0], ENDPOINTS[provider])
            self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer " + key} if key else {})
            self.assertEqual(post.call_args.kwargs["json"]["response_format"]["type"], "json_schema" if provider == "ollama" else "json_object")

    @patch("atlasflow.llm.requests.Session.post")
    def test_groq_401_switches_to_loopback_without_credentials(self, post):
        from unittest.mock import Mock
        from atlasflow.telemetry import observe
        post.side_effect = [Mock(status_code=401)] + [
            Mock(status_code=200, **{"json.return_value": {"choices": [{"message": {"content": "ok"}}]}})
            for _ in range(2)
        ]
        gateway = Gateway(Settings("g", "model", "", Path("."), "auto", "o"))

        @observe
        def run():
            for _ in range(2):
                self.assertEqual(gateway.invoke([], True).content, "ok")
            return {"status": "complete"}

        self.assertTrue(run()["trace"]["offline"])
        self.assertEqual([c.args[0] for c in post.call_args_list],
                         [ENDPOINTS["groq"], ENDPOINTS["ollama"], ENDPOINTS["ollama"]])
        for call in post.call_args_list[1:]:
            self.assertEqual(call.kwargs["headers"], {})
            self.assertTrue(call.kwargs["json"]["response_format"])

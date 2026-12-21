import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from atlasflow.api import app
from atlasflow.config import defaults, get_settings
from atlasflow.llm import ENDPOINTS, Gateway
from atlasflow.streaming import sink, stage
from atlasflow.telemetry import observe


class AnthropicTests(TestCase):
    @patch("atlasflow.llm.requests.Session.post")
    def test_messages_request_and_usage(self, post):
        post.return_value = Mock(status_code=200, **{
            "json.return_value": {"content": [{"type": "text", "text": '{"allowed":true}'}],
                                  "usage": {"input_tokens": 12, "output_tokens": 5}}
        })
        gateway = Gateway(replace(defaults(), provider="anthropic", anthropic_api_key="visitor-key"))
        reply = gateway.invoke([{"role": "system", "content": "Classify"},
                                {"role": "user", "content": "Kyoto"}], json_mode=True)
        self.assertEqual(reply.content, '{"allowed":true}')
        self.assertEqual(reply.usage_metadata, {"input_tokens": 12, "output_tokens": 5})
        call = post.call_args
        self.assertEqual(call.args[0], ENDPOINTS["anthropic"])
        self.assertEqual(call.kwargs["headers"]["x-api-key"], "visitor-key")
        self.assertEqual(call.kwargs["json"]["messages"], [{"role": "user", "content": "Kyoto"}])
        self.assertIn("Classify", call.kwargs["json"]["system"])
        self.assertEqual(call.kwargs["json"]["max_tokens"], 1024)
        self.assertNotIn("temperature", call.kwargs["json"])

    @patch("atlasflow.llm.requests.Session.post")
    def test_empty_anthropic_text_reports_safe_metadata(self, post):
        post.return_value = Mock(status_code=200, **{
            "json.return_value": {"content": [{"type": "thinking", "thinking": "private"}],
                                  "stop_reason": "max_tokens"}
        })
        gateway = Gateway(replace(defaults(), provider="anthropic", anthropic_api_key="visitor-key"))
        with self.assertRaisesRegex(RuntimeError, "stop_reason=max_tokens, blocks=thinking") as raised:
            gateway._send([{"role": "user", "content": "Check"}], json_mode=True)
        self.assertNotIn("private", str(raised.exception))
        self.assertNotIn("visitor-key", str(raised.exception))

    @patch("atlasflow.llm.requests.Session.post")
    def test_anthropic_plan_has_room_to_finish(self, post):
        post.return_value = Mock(status_code=200, **{
            "json.return_value": {"content": [{"type": "text", "text": "complete plan"}], "usage": {}}
        })
        gateway = Gateway(replace(defaults(), provider="anthropic", anthropic_api_key="visitor-key"))
        gateway._send([{"role": "user", "content": "Plan"}], json_mode=False)
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 8192)

    @patch("atlasflow.llm.requests.Session.post")
    def test_stream_deltas_and_usage(self, post):
        packets = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 8}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello"}},
            {"type": "message_delta", "usage": {"output_tokens": 2}},
        ]
        post.return_value = Mock(status_code=200)
        post.return_value.iter_lines.return_value = [b"data: " + json.dumps(p).encode() for p in packets]
        events = []
        a, b = sink.set(lambda kind, data: events.append((kind, data))), stage.set("planner")
        try:
            gateway = Gateway(replace(defaults(), provider="anthropic", anthropic_api_key="visitor-key"))
            reply = gateway.invoke([{"role": "user", "content": "Hello"}])
        finally:
            sink.reset(a)
            stage.reset(b)
        self.assertEqual(reply.content, "Hello")
        self.assertEqual(reply.usage_metadata["input_tokens"], 8)
        self.assertEqual(reply.usage_metadata["output_tokens"], 2)
        self.assertIn(("delta", "Hello"), events)
        self.assertTrue(post.call_args.kwargs["stream"])

    @patch.dict("os.environ", {"ATLASFLOW_HOST_MODELS": "0"})
    def test_visitor_key_and_custom_model_are_request_scoped(self):
        seen = []

        def inspect(message):
            seen.append((get_settings().route, get_settings().anthropic_api_key))
            return {"status": "complete"}

        with patch("atlasflow.api.create_plan", side_effect=inspect), TestClient(app) as client:
            response = client.post("/api/plans", json={"message": "Kyoto"}, headers={
                "X-Provider": "anthropic", "X-Model": "claude-custom-5",
                "Authorization": "Bearer visitor-key"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen, [({"provider": "anthropic", "model": "claude-custom-5"}, "visitor-key")])

    @patch("atlasflow.llm.requests.Session.post")
    def test_anthropic_failure_falls_back_to_ollama_without_key(self, post):
        post.side_effect = [Mock(status_code=401), Mock(status_code=200, **{
            "json.return_value": {"choices": [{"message": {"content": "local draft"}}]}
        })]
        gateway = Gateway(replace(defaults(), provider="anthropic", anthropic_api_key="visitor-key"))

        @observe
        def run():
            return {"status": "complete", "reply": gateway.invoke([{"role": "user", "content": "Kyoto"}]).content}

        result = run()
        self.assertEqual(result["reply"], "local draft")
        self.assertTrue(result["trace"]["offline"])
        self.assertEqual([call.args[0] for call in post.call_args_list],
                         [ENDPOINTS["anthropic"], ENDPOINTS["ollama"]])
        self.assertEqual(post.call_args_list[1].kwargs["headers"], {})

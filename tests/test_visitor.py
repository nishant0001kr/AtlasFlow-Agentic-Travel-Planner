from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch, Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from atlasflow.api import app
from atlasflow.workflow import graph
from atlasflow.config import defaults


class Visitors(TestCase):
    @patch.dict("os.environ", {"ATLASFLOW_HOST_MODELS": "0", "ATLASFLOW_LANGSMITH": "1"})
    @patch("atlasflow.workflow._draft_issues", return_value=[])
    @patch("atlasflow.telemetry._publish")
    @patch("atlasflow.llm.requests.Session.post")
    def test_parallel_keys(self, post, publish, _issues):
        barrier = Barrier(2)
        keys = {"groq": uuid4().hex, "openai": uuid4().hex}
        def respond(url, **kwargs):
            name = "groq" if "api.groq.com" in url else "openai"
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + keys[name])
            body = kwargs["json"]
            if "response_format" in body:
                barrier.wait(timeout=5)
                content = '{"allowed":true,"specialists":["budget"]}'
            else:
                content = "sample"
            return Mock(status_code=200, **{"json.return_value": {"choices": [{"message": {"content": content}}]}})
        post.side_effect = respond

        def run(name):
            with TestClient(app) as client:
                result = client.post("/api/plans", json={"message": "Kyoto"},
                                     headers={"X-Provider": name, "Authorization": "Bearer " + keys[name]})
                self.assertEqual(result.status_code, 200, result.text)
                tid = result.json()["thread_id"]
                state = graph.get_state({"configurable": {"thread_id": tid}})
                history = client.get("/api/activity/" + result.headers["X-Run-ID"])
                return result.text + history.text + repr(state)
        with self.assertLogs("atlasflow.activity") as logs, ThreadPoolExecutor(2) as pool:
            output = "".join(pool.map(run, keys))
        for key in keys.values():
            self.assertNotIn(key, output + repr(logs.output) + str(defaults().__dict__))
        publish.assert_not_called()
        self.assertEqual(post.call_count, 6)

    @patch.dict("os.environ", {"ATLASFLOW_HOST_MODELS": "0"})
    @patch("atlasflow.llm.requests.Session.post")
    def test_public_demo(self, post):
        with TestClient(app) as client:
            for provider in ["auto", "groq", "openai"]:
                self.assertEqual(client.post("/api/plans", headers={"X-Provider": provider},
                                             json={"message":"Kyoto"}).status_code, 400)
            result = client.post("/api/plans", json={"message":"Kyoto"}).json()
            self.assertIn("Fushimi", result["answer"])
            url = "/api/plans/" + result["thread_id"] + "/review"
            self.assertTrue(client.post(url, json={"approved":False,"feedback":"rest"}).json()["requires_review"])
            self.assertTrue(client.post(url, json={"approved":True}).json()["approved"])
        post.assert_not_called()

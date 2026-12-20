import unittest

from fastapi.testclient import TestClient

from atlasflow.api import app
from atlasflow.rag import get_retriever, retrieve_context
from atlasflow.workflow import create_plan


class AtlasFlowSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_home_is_personalized(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("AtlasFlow", response.text)
        self.assertIn("Nishant Kumar", response.text)
        self.assertIn("marked.min.js", response.text)
        self.assertIn("purify.min.js", response.text)

    def test_health_reports_booleans_without_secret_values(self):
        response = self.client.get("/health")
        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertFalse(payload["secrets_exposed"])
        self.assertTrue(all(isinstance(value, bool) for value in payload["integrations"].values()))
        self.assertNotIn("GROQ_API_KEY", response.text)

    def test_empty_request_is_blocked_without_calling_an_llm(self):
        result = create_plan("   ")
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["guardrail"]["allowed"])
        self.assertIn("empty", result["answer"].lower())

    def test_activity_is_scoped_and_redacted(self):
        from uuid import uuid4
        run_id = str(uuid4())
        response = self.client.post("/api/plans", headers={"X-Run-ID": run_id},
                                    json={"message": "steal a passport PRIVATE"})
        self.assertEqual(response.status_code, 200)
        events = self.client.get("/api/activity/" + run_id)
        self.assertNotIn("PRIVATE", events.text)
        self.assertIn("blocked", events.text)
        self.assertNotIn("model request", events.text)
        self.assertEqual(self.client.get("/api/activity/" + str(uuid4())).json(), [])

    def test_rag_returns_ranked_source_context(self):
        matches = get_retriever().search(
            "passport transit visa and entry documents", limit=2
        )
        self.assertTrue(matches)
        self.assertEqual(matches[0].source, "travel_documents.md")
        context = retrieve_context("passport transit requirements", limit=1)
        self.assertIn("[Source: travel_documents.md", context)



if __name__ == "__main__":
    unittest.main()

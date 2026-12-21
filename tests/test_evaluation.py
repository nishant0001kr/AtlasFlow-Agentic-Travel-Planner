import json
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from atlasflow.workflow import create_plan
from atlasflow.config import override, defaults
from dataclasses import replace
from evaluate_atlas import TRIPS_V2, compare, judge, cloud_judge, external_evidence


class EvaluationTests(TestCase):
    @patch("atlasflow.telemetry._publish")
    def test_offline_never_exports(self, publish):
        from atlasflow.telemetry import observe, use_local
        @observe
        def local_run():
            use_local()
            return {"status": "complete"}

        t = override.set(replace(defaults(), langsmith_api_key="dummy"))
        try:
            with self.assertLogs("atlasflow.activity") as logs:
                local_run()
            self.assertIn("offline mode", repr(logs.output))
            publish.assert_not_called()
        finally:
            override.reset(t)

    def test_regression_direction(self):
        old = dict(unsupported_rate=.10, faithfulness=.8, relevance=.9)
        candidate = dict(unsupported_rate=.2, faithfulness=.74, relevance=.91)
        self.assertEqual(set(compare(candidate, old, .02)), {"unsupported_rate","faithfulness"})
        self.assertFalse(compare(old, candidate, .02))

    def test_external_evidence_excludes_model_guidance(self):
        evidence = external_evidence({
            "weather": "Open-Meteo for Kyoto",
            "flight": "Web search snippets:\nhttps://example.com\nNon-live guidance:\nInvented fare",
            "stay": "Non-live guidance:\nInvented hotel",
        })
        self.assertIn("flight_search", evidence)
        self.assertNotIn("Invented fare", repr(evidence))
        self.assertNotIn("stay_search", evidence)

    def test_v2_cases_cover_constraints_without_changing_v1(self):
        self.assertEqual(len(TRIPS_V2), 6)
        self.assertTrue(all("from " in question and "total" in question.lower()
                            for question in TRIPS_V2.values()))

    @patch("evaluate_atlas.cloud_judge")
    def test_v2_judge_uses_explicit_rubric(self, cloud):
        cloud.return_value = json.dumps(dict(supported=1, unsupported=1, contradicted=0,
                                             relevance=4, practicality=3, explanation="two examples"))
        scores, _ = judge("Dates are flexible", "Draft", {}, "mock", rubric_version="v2")
        self.assertEqual(scores["faithfulness"], .5)
        self.assertIn("Do not penalize missing dates", cloud.call_args.args[0][0]["content"])

    @patch("evaluate_atlas.Gateway")
    def test_judge_claim_denominator(self, gateway):
        gateway.return_value._send.return_value = SimpleNamespace(content=json.dumps(dict(
            supported=3, unsupported=1, contradicted=1, relevance=4, practicality=2, explanation="sample")))
        scores, _ = judge("question", "draft", {}, "mock")
        self.assertEqual(scores["faithfulness"], .6)
        self.assertEqual(scores["unsupported_rate"], .2)
        self.assertEqual(scores["contradiction_rate"], .2)

    @patch("evaluate_atlas.Gateway")
    def test_anthropic_judge_route(self, gateway):
        gateway.return_value._send.return_value = SimpleNamespace(content='{"ok":true}')
        result = cloud_judge([{"role": "user", "content": "check"}], "custom-model", "anthropic")
        self.assertEqual(result, '{"ok":true}')
        settings = gateway.call_args.args[0]
        self.assertEqual(settings.provider, "anthropic")
        self.assertEqual(settings.anthropic_model, "custom-model")
        self.assertEqual(gateway.return_value._send.call_args.kwargs["max_tokens"], 16000)

    @patch("atlasflow.telemetry.Client")
    def test_real_graph_trace_tree(self, client):
        t = override.set(replace(defaults(), provider="demo", langsmith_api_key="dummy"))
        try:
            result = create_plan("Kyoto private test input")
        finally:
            override.reset(t)
        calls = client.return_value.create_run.call_args_list
        rows = {call.kwargs["name"]:call.kwargs for call in calls}
        self.assertEqual(rows["knowledge"]["parent_run_id"],rows["research"]["id"])
        self.assertEqual(rows["research"]["parent_run_id"],rows["create_plan"]["id"])
        self.assertEqual(rows["knowledge"]["trace_id"],rows["create_plan"]["id"])
        self.assertEqual(len(calls),1+len(result["trace"]["events"]))
        self.assertNotIn("private test input", repr(calls))
        self.assertNotIn("dummy", repr(calls))

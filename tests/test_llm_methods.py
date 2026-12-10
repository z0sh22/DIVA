import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import run
from src.agent import run_agent, verify
from src.baseline import predict
from src.llm import LLMClient, LLMError, LLMResponseError, encode_json


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "examples" / "inputs.jsonl"
CLAIM = "Method Z achieves 82.0% accuracy on Dataset A."
BLOCK = {"bid": "b1", "text": "Method Z reached 82.0% on Dataset A.", "page": 4}


def model_output(verdict="warranted", bids=("b1",), tags=(), rationale="Block b1 reports 82.0% on Dataset A."):
    return {
        "verdict": verdict,
        "confidence": 0.8,
        "predicted_eids": list(bids),
        "issue_tags": list(tags),
        "rationale_short": rationale,
    }


class VerificationTests(unittest.TestCase):
    def test_verdicts_pass_through_with_grounded_evidence(self):
        cases = (
            (CLAIM, model_output()),
            ("Method Z achieves 92.0% accuracy on Dataset A.",
             model_output("contradicted", tags=("numerical_inconsistency",), rationale="b1 reports 82.0%, not 92.0%.")),
            ("Method Z achieves 82.0% accuracy on all datasets.",
             model_output("overclaimed", tags=("unsupported_generalization",), rationale="b1 only covers Dataset A.")),
            ("Method Z outperforms Method X.", model_output("insufficient", (), ("evidence_missing_or_incomplete",),
                                                            "A score for Method X is missing.")),
        )
        for claim, response in cases:
            with self.subTest(verdict=response["verdict"]):
                client = Mock()
                client.complete.return_value = response
                unrelated = {"bid": "b2", "text": "Study description.", "page": 1}
                result = verify("demo_01", claim, [BLOCK, unrelated], client=client)
                self.assertEqual(result, {
                    "claim": claim,
                    "evidence": [BLOCK] if response["predicted_eids"] else [],
                    "verdict": response["verdict"],
                    "rationale": response["rationale_short"],
                    "confidence": response["confidence"],
                    "issue_tags": response["issue_tags"],
                })
                client.complete.assert_called_once()
                self.assertEqual(client.complete.call_args.args[1], {"claim": claim, "evidence": [BLOCK, unrelated]})

    def test_empty_evidence_needs_no_model(self):
        client = Mock()
        self.assertEqual(verify("demo_01", CLAIM, [], client=client)["verdict"], "insufficient")
        client.complete.assert_not_called()

    def test_bad_evidence_input_fails_before_model_call(self):
        client = Mock()
        with self.assertRaisesRegex(ValueError, "evidence.bid"):
            verify("demo_01", CLAIM, [{"text": "Missing an ID"}], client=client)
        client.complete.assert_not_called()

    def test_rejects_bad_model_predictions(self):
        for response, error in (
            (model_output(bids=("unknown",)), "unavailable bid"),
            (model_output(bids=()), "requires at least one evidence block"),
            (model_output(tags=("invalid_tag",)), "issue_tags"),
            ({**model_output(), "confidence": 2.0}, "confidence"),
            ({**model_output(), "instance_id": "other"}, "without instance_id"),
        ):
            with self.subTest(error=error):
                client = Mock()
                client.complete.return_value = response
                with self.assertRaisesRegex(LLMResponseError, error):
                    verify("demo_01", CLAIM, [BLOCK], client=client)
                client.complete.assert_called_once()

    def test_api_error_is_distinct_from_insufficient(self):
        client = Mock()
        client.complete.side_effect = LLMError("timeout")
        with self.assertRaisesRegex(LLMError, "timeout"):
            verify("demo_01", CLAIM, [BLOCK], client=client)

    def test_agent_passes_verification_to_self_check(self):
        record = run.read_inputs(INPUT)[0]
        model = Mock()
        model.complete.return_value = model_output(bids=("b004",), rationale="See b004.")
        self_check = Mock(return_value={"instance_id": record["instance_id"], **model.complete.return_value})
        self.assertEqual(run_agent(record, self_check=self_check, client=model), self_check.return_value)
        instance_id, verification, paper = self_check.call_args.args
        self.assertEqual(instance_id, record["instance_id"])
        self.assertIn("b004", [block["bid"] for block in paper["blocks"]])
        self.assertEqual([block["bid"] for block in verification["evidence"]], ["b004"])
        self.assertNotIn("article", model.complete.call_args.args[1])


class BaselineTests(unittest.TestCase):
    def test_baseline_sends_the_full_article_in_source_order(self):
        record = run.read_inputs(INPUT)[0]
        client = Mock()
        client.complete.return_value = model_output(bids=("b004",))
        with self.assertLogs("src.baseline", level="INFO") as logs:
            prediction = predict(record, client=client)
        client.complete.assert_called_once()
        context = client.complete.call_args.args[1]
        self.assertTrue(context["article_complete"])
        with open(record["article_path"], encoding="utf-8") as source:
            self.assertEqual(context["article"], json.load(source))
        self.assertEqual(context["claim"], record["claim"]["text"])
        self.assertNotIn("evidence", context)
        self.assertEqual(prediction["instance_id"], record["instance_id"])
        self.assertIn("block_fraction=1.0000 text_fraction=1.0000", logs.output[0])

    def test_baseline_selects_whole_blocks_within_configured_budget(self):
        record = run.read_inputs(INPUT)[0]
        client = Mock()
        client.complete.return_value = model_output("insufficient", (), rationale="The metric is missing.")
        predict(record, client=client, max_context_bytes=520)
        context = client.complete.call_args.args[1]
        blocks = context["article"]["blocks"]
        self.assertFalse(context["article_complete"])
        self.assertLessEqual(len(encode_json(context).encode("utf-8")), 520)
        with open(record["article_path"], encoding="utf-8") as source:
            originals = json.load(source)["blocks"]
        self.assertEqual(blocks, [block for block in originals if block in blocks])
        omitted = next(block["bid"] for block in originals if block not in blocks)
        client.complete.return_value = model_output(bids=(omitted,))
        with self.assertRaisesRegex(LLMResponseError, "unavailable bid"):
            predict(record, client=client, max_context_bytes=520)

    def test_baseline_rejects_unexpected_annotations(self):
        client = Mock()
        record = {**run.read_inputs(INPUT)[0], "supporting_eids": ["b004"]}
        with self.assertRaisesRegex(ValueError, "supporting_eids"):
            predict(record, client=client)
        client.complete.assert_not_called()


class ClientTests(unittest.TestCase):
    @staticmethod
    def _provider_response(content):
        return BytesIO(json.dumps({
            "model": "model-test-2026",
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"completion_tokens": 30, "prompt_tokens": 75},
        }).encode("utf-8"))

    def test_client_retries_transient_errors_and_logs_cost(self):
        success = self._provider_response(json.dumps(model_output()))
        error = HTTPError("https://example.test", 429, "Rate limit", None, BytesIO())
        client = LLMClient("https://example.test/v1", "test-key", "model-test", rates=(1, 2))
        with patch("src.llm.urlopen", side_effect=[error, TimeoutError(), success]) as open_url:
            with patch("src.llm.time.sleep") as delay, self.assertLogs("src.llm", level="INFO") as logs:
                response = client.complete("Return JSON", {"claim": CLAIM}, instance_id="demo_01", stage="baseline")
        self.assertEqual(response, model_output())
        self.assertEqual(open_url.call_count, 3)
        self.assertEqual([call.args[0] for call in delay.call_args_list], [1, 2])
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertIn("calls=3", logs.output[-1])
        self.assertIn("estimated_usd=0.000135", logs.output[-1])

    def test_client_rejects_malformed_json_without_replaying(self):
        client = LLMClient("https://example.test/v1", "test-key", "model-test")
        for content in ('{"verdict":', '{"confidence":NaN}', '{"verdict":1,"verdict":2}'):
            with self.subTest(content=content), patch("src.llm.urlopen", return_value=self._provider_response(content)) as call:
                with self.assertRaisesRegex(LLMResponseError, "invalid JSON"):
                    client.complete("Return JSON", {}, instance_id="demo_01", stage="verification")
                call.assert_called_once()


class CliTests(unittest.TestCase):
    def test_baseline_cli_writes_prediction_schema(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "llm_raw.jsonl"
            client = Mock()
            response = model_output(bids=("b004",), rationale="See b004.")
            client.complete.return_value = response
            with (patch("run.LLMClient.from_env", return_value=client), patch("run.logging.basicConfig"),
                  patch.dict("run.os.environ", {"SCIAUDIT_CONTEXT_BYTES": "48000"})):
                run.main(["--method", "baseline", "--input", str(INPUT), "--output", str(output)])
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"instance_id": "demo_01", **response})
            client.complete.assert_called_once()

    def test_failed_batch_preserves_prior_predictions(self):
        records = [{"instance_id": "demo_01"}, {"instance_id": "demo_02"}]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "predictions.jsonl"
            output.write_text("previous output", encoding="utf-8")
            predict_one = Mock(side_effect=[model_output(), LLMError("timeout")])
            with self.assertRaisesRegex(RuntimeError, "demo_02: timeout"):
                run.write_predictions(records, output, predict_one)
            self.assertEqual(output.read_text(encoding="utf-8"), "previous output")
            self.assertEqual(list(output.parent.iterdir()), [output])

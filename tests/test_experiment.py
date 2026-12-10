import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from scripts.experiment import ExperimentClient
from scripts.import_dataset import merge_rows
from scripts.summarize_experiment import empty_retrieval_predictions, reference_report
from src.llm import LLMError


class ExperimentTests(unittest.TestCase):
    def test_self_check_retry_reuses_successful_verification(self):
        response = {'verdict': 'warranted', 'confidence': .8, 'predicted_eids': ['b1'],
                    'issue_tags': [], 'rationale_short': 'Supported by b1.'}
        client = Mock(last_call={'attempts': 1, 'usage': None, 'reported_model': None})
        client.complete.side_effect = [response, LLMError('HTTP 429'), response]
        verification = {'evidence': [{'bid': 'b1'}]}
        self_check = {'article': {'blocks': [{'bid': 'b1'}]}}
        with TemporaryDirectory() as temporary:
            stages = Path(temporary) / 'stages'
            stages.mkdir()
            tracked = ExperimentClient(client, stages, 0)
            tracked.complete('judge', verification, instance_id='claim', stage='verification')
            with self.assertRaisesRegex(LLMError, '429'):
                tracked.complete('check', self_check, instance_id='claim', stage='self_check')
            resumed = ExperimentClient(client, stages, 0)
            self.assertEqual(resumed.complete('judge', verification, instance_id='claim', stage='verification'), response)
            self.assertEqual(resumed.complete('check', self_check, instance_id='claim', stage='self_check'), response)
            calls = [json.loads(line) for line in (stages.parent / 'calls.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(client.complete.call_count, 3)
        self.assertEqual([row['status'] for row in calls], ['ok', 'error', 'ok'])

    def test_conflicting_input_is_preserved(self):
        original = {'instance_id': 'claim', 'claim': {'text': 'Original'}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'inputs.jsonl'
            path.write_text(json.dumps(original) + '\n', encoding='utf-8')
            self.assertEqual(merge_rows(path, [original], 'instance_id'), [original])
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                merge_rows(path, [{'instance_id': 'claim', 'claim': {'text': 'Changed'}}], 'instance_id')
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), original)

    def test_draft_agreement_does_not_score_unverified_bids(self):
        predictions = {'claim': {'verdict': 'warranted', 'predicted_eids': ['b1']}}
        draft = {'claim': {'verdict_table_draft': 'warranted', 'candidate_eids_UNVERIFIED': ['b1']}}
        report = reference_report(predictions, draft, {'claim': 'paper'}, draft=True)
        self.assertEqual(report['all']['verdict']['accuracy'], 1.0)
        self.assertEqual(report['paper']['n'], 1)
        self.assertIsNone(report['all']['evidence'])

    def test_empty_retrieval_preserves_deterministic_verification(self):
        log = ("INFO src.agent retrieval instance_id='claim' bids=[]\n"
               "INFO src.agent verification instance_id='claim' verdict=insufficient bids=[] confidence=0.0 "
               "issue_tags=['evidence_missing_or_incomplete'] rationale='No matching blocks.'\n"
               "INFO src.agent retrieval instance_id='other' bids=['b1']\n"
               "INFO src.agent verification instance_id='other' verdict=insufficient bids=[] confidence=0.0 "
               "issue_tags=['evidence_missing_or_incomplete'] rationale='Retrieved blocks do not settle it.'\n")
        self.assertEqual(empty_retrieval_predictions(log)['claim']['rationale_short'], 'No matching blocks.')
        self.assertNotIn('other', empty_retrieval_predictions(log))

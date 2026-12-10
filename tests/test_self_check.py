import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from src.self_check import self_check
from src.llm import LLMResponseError

class SelfCheckTests(TestCase):
    def setUp(self):
        self.paper = json.loads(Path('data/examples/SYNTH_P01.json').read_text())
        self.block = self.paper['blocks'][0]
        self.previous = dict(claim='Synthetic claim', evidence=[self.block], verdict='warranted', rationale='Initial judgment', confidence=.8, issue_tags=[])
        self.client = Mock()
        self.client.complete.return_value = dict(verdict='contradicted', confidence=.9, predicted_eids=[self.block['bid']], issue_tags=['numerical_inconsistency'], rationale_short='Synthetic corrected judgment.')
    def test_corrected(self):
        with self.assertLogs('src.self_check', 'INFO'):
            result = self_check('test', self.previous, self.paper, client=self.client)
        self.assertEqual(result['verdict'], 'contradicted')
        self.client.complete.assert_called_once()
        self.assertEqual(self.client.complete.call_args.args[1]['article'], self.paper)
    def test_unknown_output(self):
        self.client.complete.return_value['predicted_eids'] = ['unknown']
        with self.assertRaises(LLMResponseError):
            self_check('test', self.previous, self.paper, client=self.client)
    def test_unknown_input_flagged(self):
        self.previous['evidence'] = [{'bid':'unknown','text':'fake'}]
        self_check('test', self.previous, self.paper, client=self.client)
        self.assertEqual(self.client.complete.call_args.args[1]['unknown_bids'], ['unknown'])
    def test_api_failure_propagates(self):
        self.client.complete.side_effect = LLMResponseError('failure')
        with self.assertRaises(LLMResponseError):
            self_check('test', self.previous, self.paper, client=self.client)

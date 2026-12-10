"""Tests for the scoring and completeness tools; no network calls."""
import unittest
from tempfile import TemporaryDirectory

from scripts.score import correction_summary, evaluate
from scripts.check_submission import check


class ScoreTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix(self):
        gold = {'a': {'method':'final', 'review_status':'agreed', 'verdict':'warranted','supporting_eids':['b1']},
                'b': {'method':'final', 'review_status':'resolved','verdict':'contradicted','supporting_eids':['b2']}}
        pred = {'a': {'verdict':'warranted','predicted_eids':['b1', 'b3']},
                'b': {'verdict':'insufficient','predicted_eids':[]}}
        result = evaluate(pred, gold)
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['verdict']['accuracy'], 0.5)
        self.assertAlmostEqual(result['verdict']['macro_f1_four_classes'], 0.25)
        self.assertAlmostEqual(result['evidence']['precision'], 0.5)
        self.assertAlmostEqual(result['evidence']['recall'], 0.5)
        self.assertAlmostEqual(result['evidence']['f1'], 0.5)
        self.assertEqual(result['verdict']['confusion_matrix']['contradicted']['insufficient'], 1)

    def test_evidence_f1_without_overlap(self):
        for predicted, supporting, expected in (
            (['b1'], ['b2'], 0.0),
            ([], ['b2'], 0.0),
            ([], [], None),
        ):
            with self.subTest(predicted=predicted, supporting=supporting):
                gold = {'a': {'method': 'final', 'review_status': 'agreed',
                              'verdict': 'insufficient', 'supporting_eids': supporting}}
                pred = {'a': {'verdict': 'insufficient', 'predicted_eids': predicted}}
                self.assertEqual(evaluate(pred, gold)['evidence']['f1'], expected)

    def test_refuse_unreviewed_gold(self):
        with self.assertRaises(ValueError):
            evaluate({'a':{'verdict':'warranted','predicted_eids':[]}},
                     {'a':{'method':'manual','review_status':'draft','verdict':'warranted','supporting_eids':[]}})

    def test_refuse_different_ids(self):
        with self.assertRaises(ValueError):
            evaluate({'x':{}}, {'y':{}})

    def test_human_corrections_counts_each_claim_once(self):
        raw = {key: {'verdict': 'warranted', 'predicted_eids': ['b1']} for key in ('a', 'b', 'c')}
        corrected = {
            'a': {'method': 'agent_corrected', 'verdict': 'contradicted', 'supporting_eids': ['b2'], 'human_minutes': 1},
            'b': {'method': 'agent_corrected', 'verdict': 'warranted', 'supporting_eids': ['b2'], 'human_minutes': 2},
            'c': {'method': 'agent_corrected', 'verdict': 'warranted', 'supporting_eids': ['b1'], 'human_minutes': 3},
        }
        result = correction_summary(corrected, raw)
        self.assertEqual(result['claims_corrected'], 2)
        self.assertAlmostEqual(result['human_correction_rate'], 2 / 3)
        self.assertAlmostEqual(result['verdict_correction_rate'], 1 / 3)
        self.assertAlmostEqual(result['evidence_correction_rate'], 2 / 3)
        self.assertEqual(result['total_human_minutes'], 6)
        self.assertEqual(result['mean_human_minutes'], 2)

    def test_incomplete_submission_reports_missing(self):
        with TemporaryDirectory() as directory:
            result = check(directory, allow_incomplete=True)
        self.assertFalse(result['ok'])
        self.assertIn('inputs.jsonl required for cross-file checks', result['issues'])


if __name__ == '__main__':
    unittest.main()

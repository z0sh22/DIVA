import copy
import unittest

from scripts.final_analysis import evidence_overlap, final_scores, transitions
from scripts.robustness import validate_manifest_review_updates
from scripts.run_robustness import validate_variants


class FinalSubmissionTests(unittest.TestCase):
    def test_exact_bid_metrics_and_unresolved_transitions(self):
        evidence = evidence_overlap([({'b1', 'b2'}, {'b2', 'b3'}), (set(), set())])
        self.assertEqual((evidence['precision'], evidence['recall'], evidence['f1']), (.5, .5, .5))
        result = transitions([{'instance_id': 'a', 'verification_verdict': 'insufficient', 'agent_verdict': 'overclaimed'}],
                             {'a': 'contradicted'})
        self.assertEqual(result['categories']['changed_still_nonmatching'], 1)
        self.assertEqual(result['categories']['towards_reference'], 0)

    def test_final_scores_distinguish_empty_overlap_from_exact_match(self):
        predictions = {
            'a': {'verdict': 'insufficient', 'predicted_eids': []},
            'b': {'verdict': 'warranted', 'predicted_eids': ['b1']},
        }
        gold = {
            key: {'method': 'final', 'review_status': 'agreed', 'verdict': row['verdict'], 'supporting_eids': bids}
            for (key, row), bids in zip(predictions.items(), ([], ['b2']))
        }
        report = final_scores(predictions, gold)
        self.assertEqual(report['verdict']['macro_precision_four_classes'], .5)
        self.assertEqual(report['verdict']['macro_recall_four_classes'], .5)
        evidence = report['evidence']
        self.assertEqual(evidence['f1'], 0)
        self.assertEqual(evidence['macro_by_claim']['f1'], {'value': 0, 'n': 1})
        self.assertEqual(evidence['exact_match'], {'count': 1, 'rate': .5})
        empty_case = final_scores({'a': predictions['a']}, {'a': gold['a']})['evidence']
        self.assertIsNone(empty_case['f1'])
        self.assertEqual(empty_case['macro_by_claim']['f1'], {'value': None, 'n': 0})

    def test_ai_review_does_not_allow_modified_article_values(self):
        base = {'paper_id': 'P', 'blocks': [{'bid': 'b', 'text': '82.1% accuracy'}]}
        original, variants, manifest = {}, {}, []
        for i in range(8):
            key = f'i{i}'
            row = {'instance_id': key, 'paper_id': 'P', 'article_path': 'original', 'claim': {'text': f'Claim {i}'}}
            original[key] = row
            for kind in ('claim_paraphrase', 'article_format'):
                vid = f'{key}__{kind}'
                variants[vid] = ({**row, 'instance_id': vid, 'claim': {'text': f'Rewritten {i}'}}
                                 if kind == 'claim_paraphrase' else {**row, 'instance_id': vid, 'article_path': 'formatted'})
                manifest.append({'source_instance_id': key, 'variant_instance_id': vid, 'transformation': kind,
                                 'semantic_equivalence_checked': False, 'checked_by': '',
                                 'ai_equivalence_checked': True, 'equivalence_note': 'AI-prechecked'})
        formatted = copy.deepcopy(base)
        formatted['blocks'][0]['text'] = '\n82.1% accuracy\n'
        articles = {'original': base, 'formatted': formatted}
        validate_variants(original, {'original': base}, variants, articles, manifest)
        reviewed = [dict(row, semantic_equivalence_checked=True) if row['transformation'] == 'claim_paraphrase'
                    else row.copy() for row in manifest]
        validate_manifest_review_updates(manifest, reviewed)
        validate_variants(original, {'original': base}, variants, articles, reviewed)
        reviewed[0]['equivalence_note'] = 'Different paraphrase provenance'
        with self.assertRaisesRegex(ValueError, 'changes more than approval'):
            validate_manifest_review_updates(manifest, reviewed)
        formatted['blocks'][0]['text'] = '\n82.2% accuracy\n'
        with self.assertRaisesRegex(ValueError, 'formatting changes scientific content'):
            validate_variants(original, {'original': base}, variants, articles, manifest)

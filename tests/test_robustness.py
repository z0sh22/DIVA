import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from scripts.robustness import prepare, score, write_rows
from scripts.validate import read_rows

class RobustnessTests(TestCase):
    def test_prepare_and_score(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper = Path('data/examples/SYNTH_P01.json')
            doc = json.loads(paper.read_text())
            inputs = [dict(instance_id=str(i),paper_id=doc['paper_id'],article_path=str(paper),claim={'text':'Claim '+str(i)}) for i in range(8)]
            edits = [dict(instance_id=str(i),paraphrase='Rephrased '+str(i),semantic_equivalence_checked=True,checked_by='test reviewer') for i in range(8)]
            write_rows(root/'source.jsonl',inputs); write_rows(root/'edits.jsonl',edits)
            prepare(root/'source.jsonl',root/'edits.jsonl',root/'out')
            variants = read_rows(root/'out/inputs.jsonl')
            self.assertEqual(len(variants),16)
            formatted = json.loads(Path(variants['0__article_format']['article_path']).read_text())
            self.assertEqual([b['bid'] for b in formatted['blocks']],[b['bid'] for b in doc['blocks']])
            self.assertEqual([b['text'].strip() for b in formatted['blocks']],[b['text'].strip() for b in doc['blocks']])
            for name, keys in [('original',map(str,range(8))),('variants',variants)]:
                write_rows(root/(name+'.jsonl'),[dict(instance_id=k,verdict='warranted',confidence=.9,
                            predicted_eids=['b001'],issue_tags=[],rationale_short='Fixture') for k in keys])
            gold = [dict(instance_id=str(k), method='final', verdict='warranted', supporting_eids=['b001'],
                         rationale='Fixture', annotator_id='student_a', reviewer_id='student_b',
                         changes_from_raw=[], review_status='agreed', human_minutes=1) for k in range(8)]
            write_rows(root/'gold.jsonl',gold)
            args = root/'original.jsonl',root/'variants.jsonl',root/'gold.jsonl',root/'out/manifest.jsonl'
            result=score(*args, original_inputs=root/'source.jsonl')
            self.assertEqual(result['article_format']['verdict_same']['fraction'],1)
            gold[0]['method'] = 'manual'
            write_rows(root/'gold.jsonl',gold)
            with self.assertRaisesRegex(ValueError, 'accuracy requires'):
                score(*args, original_inputs=root/'source.jsonl')

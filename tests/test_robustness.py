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
            for name, keys in [('original',map(str,range(8))),('variants',variants),('gold',map(str,range(8)))]:
                write_rows(root/(name+'.jsonl'),[dict(instance_id=k,verdict='warranted',predicted_eids=['b001']) for k in keys])
            result=score(root/'original.jsonl',root/'variants.jsonl',root/'gold.jsonl',root/'out/manifest.jsonl')
            self.assertEqual(result['article_format']['verdict_same']['fraction'],1)

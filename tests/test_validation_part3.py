import json
from pathlib import Path
from unittest import TestCase
from src.validation import validate_annotation, validate_review
from scripts.validate import input_index

class ValidationTests(TestCase):
    def test_examples(self):
        inputs,papers=input_index('data/examples/inputs.jsonl')
        for name,fn in [('final_annotations',validate_annotation),('reviews',validate_review)]:
            for line in Path('data/examples/'+name+'.jsonl').read_text().splitlines():
                row=json.loads(line); key=row['instance_id']; bids={b['bid'] for b in papers[inputs[key]['article_path']]['blocks']}
                fn(row,key,bids)
    def test_independent_review(self):
        row=dict(instance_id='x',author_id='a',reviewer_id='a',agreed=True,source_checked=True,note='test')
        with self.assertRaises(ValueError): validate_review(row,'x',set())

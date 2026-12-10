import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.paper_loader import load_paper
from src.retrieval import retrieve


class RetrievalTests(unittest.TestCase):
    def test_numeric_match_returns_original_block(self):
        blocks = [
            {"bid": "b1", "text": "Control group scored 72%.", "page": 2},
            {"bid": "b2", "text": "90%", "label": "Accuracy"},
        ]
        result = retrieve("Accuracy 90.00%", blocks, top_k=1)
        self.assertEqual(result, {
            "claim": "Accuracy 90.00%",
            "evidence": [{"bid": "b2", "text": "90%", "page": None}],
        })

    def test_returns_empty_list_without_matching_blocks(self):
        blocks = [{"bid": "b1", "text": "Control", "page": 2}]
        self.assertEqual(retrieve("accuracy", blocks)["evidence"], [])
        self.assertEqual(retrieve("control", [])["evidence"], [])
        self.assertEqual(retrieve("control", blocks, top_k=0)["evidence"], [])

    def test_malformed_claim_is_reported(self):
        with self.assertRaisesRegex(ValueError, "claim"):
            retrieve({"text": "Control"}, [])


class PaperLoaderTests(unittest.TestCase):
    def test_loads_project_example(self):
        path = Path(__file__).resolve().parents[1] / "data" / "examples" / "SYNTH_P01.json"
        self.assertEqual(load_paper(path)["paper_id"], "SYNTH_P01")

    def test_duplicate_block_id_is_reported(self):
        block = {"bid": "b1", "kind": "text", "text": "Accuracy"}
        paper = {"paper_id": "P1", "title": "Test paper", "blocks": [block, block]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            path.write_text(json.dumps(paper), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate block ID: b1"):
                load_paper(path)

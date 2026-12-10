"""Export HSP and RFT blocks from the supplied Retrieval.ipynb to local paper JSON."""

import argparse
import ast
import base64
import json
import zlib
from pathlib import Path

from src.paper_loader import validate_paper


PAPERS = {
    "packed": (
        "HSP",
        "HellaSwag-Pro: A Large-Scale Bilingual Benchmark for Evaluating the Robustness of LLMs in Commonsense Reasoning",
        "https://aclanthology.org/2025.findings-acl.472/",
    ),
    "rft_data": (
        "RFT",
        "Does Reinforcement Fine-Tuning Improve Generalization of LLM Agents? An Empirical Study",
        "https://proceedings.mlr.press/v306/xi26b.html",
    ),
}


def export_papers(notebook_path, output_dir):
    notebook = json.loads(notebook_path.read_text(encoding="utf-8-sig"))
    papers = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                continue
            name = node.targets[0].id
            if name not in PAPERS:
                continue
            paper_id, title, source_url = PAPERS[name]
            packed = ast.literal_eval(node.value)
            data = json.loads(zlib.decompress(base64.b64decode(packed, validate=True)))
            blocks = data["blocks"] if isinstance(data, dict) else data
            for block in blocks:
                block.setdefault("kind", "other")
            paper = {"paper_id": paper_id, "title": title, "source": {"url": source_url}, "blocks": blocks}
            validate_paper(paper)
            papers[paper_id] = paper

    missing = {paper_id for paper_id, _, _ in PAPERS.values()} - papers.keys()
    if missing:
        raise ValueError(f"paper data missing from notebook: {', '.join(sorted(missing))}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {output_dir / f"{paper_id}.json": paper for paper_id, paper in papers.items()}
    for path in paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    for path, paper in paths.items():
        with path.open("x", encoding="utf-8") as output:
            json.dump(paper, output, ensure_ascii=False, indent=2)
            output.write("\n")
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        export_papers(args.notebook, args.output_dir)
    except (KeyError, OSError, SyntaxError, TypeError, ValueError, zlib.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

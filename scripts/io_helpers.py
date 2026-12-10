"""Shared JSONL readers for evaluation tools (independent of scripts.validate)."""
import json
from pathlib import Path
from src.paper_loader import load_paper
from src.validation import validate_input


def read_rows(path):
    rows = {}
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get('instance_id'), str):
                raise ValueError('missing instance_id')
            key = row['instance_id']
            if key in rows:
                raise ValueError('duplicate instance_id')
            rows[key] = row
        except ValueError as exc:
            raise ValueError(f'{path}:{number}: {exc}') from exc
    if not rows:
        raise ValueError(f'{path}: empty file')
    return rows


def input_index(path):
    rows = read_rows(path)
    papers = {}
    for key, row in rows.items():
        validate_input(row)
        paper = papers.get(row['article_path'])
        if paper is None:
            paper = papers[row['article_path']] = load_paper(row['article_path'])
        if paper['paper_id'] != row['paper_id']:
            raise ValueError(f'{key}: paper_id mismatch')
    return rows, papers

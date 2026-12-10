"""Validate paper and JSONL files from the repository root."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_paper
from src.validation import validate_input, validate_prediction, validate_annotation, validate_review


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', required=True, choices=['paper','input','prediction','annotation','review'])
    p.add_argument('--path', required=True)
    p.add_argument('--inputs')
    a = p.parse_args()
    try:
        if a.kind == 'paper':
            load_paper(a.path); count = 1
        elif a.kind == 'input':
            count = len(input_index(a.path)[0])
        else:
            if not a.inputs:
                raise ValueError('--inputs is required')
            inputs, papers = input_index(a.inputs)
            rows = read_rows(a.path)
            validator = {'prediction': validate_prediction, 'annotation': validate_annotation, 'review': validate_review}[a.kind]
            for key, row in rows.items():
                if key not in inputs:
                    raise ValueError(f'unknown instance_id: {key}')
                validator(row, key, {b['bid'] for b in papers[inputs[key]['article_path']]['blocks']})
            count = len(rows)
        print(f'OK: {count} record(s)')
    except (ValueError, OSError) as exc:
        p.exit(1, f'{exc}\n')

if __name__ == '__main__':
    main()

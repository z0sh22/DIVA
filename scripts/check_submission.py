"""Check which deliverables exist and validate existing data before submission.

For incomplete experiments use --allow-incomplete; strict mode requires all files.
"""
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.io_helpers import read_rows, input_index
from src.validation import validate_prediction, validate_annotation, validate_review

FILES = {
    'inputs': 'inputs.jsonl', 'sources': 'paper_sources.jsonl', 'manual': 'manual.jsonl',
    'llm_raw': 'llm_raw.jsonl', 'llm_corrected': 'llm_corrected.jsonl',
    'agent_raw': 'agent_raw.jsonl', 'agent_corrected': 'agent_corrected.jsonl',
    'reviews': 'reviews.jsonl', 'final': 'final_annotations.jsonl',
}


def check(data_dir, allow_incomplete=False):
    data_dir = Path(data_dir)
    available, issues = {}, []
    loaded = {}
    for key, filename in FILES.items():
        path = data_dir / filename
        if not path.is_file() or not path.stat().st_size:
            available[key] = 0
            if not allow_incomplete:
                issues.append(f'missing or empty: {filename}')
        else:
            try:
                if key == 'inputs':
                    rows, papers = input_index(path)
                elif key == 'sources':
                    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
                    if not rows or any(not isinstance(row, dict) for row in rows):
                        raise ValueError('invalid source records')
                else:
                    rows = read_rows(path)
                available[key] = len(rows)
                loaded[key] = rows
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
                available[key] = 0
                issues.append(f'{filename}: {exc}')
    if not available['inputs']:
        return {'counts': available, 'issues': issues + ['inputs.jsonl required for cross-file checks'], 'ok': False}
    inputs, papers = input_index(data_dir / 'inputs.jsonl')
    if available['sources']:
        source_ids = [row.get('paper_id') for row in loaded['sources']]
        if any(not isinstance(key, str) or not key.strip() for key in source_ids):
            issues.append('paper_sources.jsonl: every row must have a nonempty paper_id')
        elif len(set(source_ids)) != len(source_ids) or set(source_ids) != {row['paper_id'] for row in inputs.values()}:
            issues.append('paper_sources.jsonl: paper IDs must be unique and match inputs')
    bid_index = {key: {b['bid'] for b in papers[row['article_path']]['blocks']} for key, row in inputs.items()}
    for key, filename in FILES.items():
        if key in ('inputs', 'sources') or not available[key]:
            continue
        try:
            rows = loaded[key]
            if set(rows) != set(inputs):
                issues.append(f'{filename}: instance IDs differ from inputs (missing {len(set(inputs)-set(rows))}, extra {len(set(rows)-set(inputs))})')
            for iid, row in rows.items():
                if iid not in inputs:
                    continue
                if key in ('llm_raw', 'agent_raw'):
                    validate_prediction(row, iid, bid_index[iid])
                elif key == 'reviews':
                    validate_review(row, iid, bid_index[iid])
                else:
                    validate_annotation(row, iid, bid_index[iid])
                    expected = {'manual': 'manual', 'llm_corrected': 'llm_corrected',
                                'agent_corrected': 'agent_corrected', 'final': 'final'}[key]
                    if row['method'] != expected:
                        issues.append(f'{filename}: {iid} method should be {expected}')
        except (ValueError, KeyError, OSError) as exc:
            issues.append(f'{filename}: {exc}')
    if not allow_incomplete and all(available[key] for key in ('manual', 'reviews', 'final')):
        for iid in set(inputs) & loaded['manual'].keys() & loaded['reviews'].keys() & loaded['final'].keys():
            manual, review, final = (loaded[key][iid] for key in ('manual', 'reviews', 'final'))
            if (review.get('source_checked') is not True or review.get('author_id') != manual.get('annotator_id')
                    or review.get('reviewer_id') != final.get('reviewer_id')):
                issues.append(f'{iid}: final annotation lacks a matching independent source review')
    return {'counts': available, 'issues': issues, 'ok': not issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/submission'))
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args(argv)
    result = check(args.data_dir, args.allow_incomplete)
    for name, count in result['counts'].items():
        print(f'{FILES[name]}: {count} record(s)')
    for issue in result['issues']:
        print('ISSUE:', issue)
    if not result['ok']:
        parser.exit(1)
    print('OK' if not args.allow_incomplete else 'OK (incomplete allowed)')


if __name__ == '__main__':
    main()

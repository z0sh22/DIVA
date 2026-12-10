"""Create empty human review forms alongside, never inside, submission JSONL."""

import argparse
import csv
import json
from pathlib import Path

from scripts.io_helpers import read_rows


def create_forms(submission, output):
    inputs = read_rows(submission / 'inputs.jsonl')
    output.mkdir(parents=True, exist_ok=True)
    common = ('instance_id', 'paper_id', 'claim', 'article_path')
    annotation = ('method', 'verdict', 'supporting_eids', 'rationale', 'annotator_id', 'reviewer_id',
                  'changes_from_raw', 'review_status', 'human_minutes')
    paths = []
    for mode in ('manual', 'reviews', 'final', 'llm_corrected', 'agent_corrected'):
        human_fields = ('author_id', 'reviewer_id', 'agreed', 'source_checked', 'note', 'suggested_verdict',
                        'suggested_eids') if mode == 'reviews' else annotation
        raw_fields = ('raw_verdict', 'raw_predicted_eids', 'raw_rationale') if mode.endswith('_corrected') else ()
        raw = read_rows(submission / mode.replace('_corrected', '_raw.jsonl')) if raw_fields else {}
        path = output / f'{mode}.csv'
        if path.exists():
            print(f'Preserved {path}')
            continue
        with path.open('x', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=common + raw_fields + human_fields)
            writer.writeheader()
            for key, row in inputs.items():
                entry = {**{k: row[k] for k in ('instance_id', 'paper_id', 'article_path')}, 'claim': row['claim']['text']}
                if mode != 'reviews':
                    entry['method'] = mode
                if raw_fields:
                    r = raw[key]
                    entry.update(raw_verdict=r['verdict'], raw_predicted_eids=json.dumps(r['predicted_eids']),
                                 raw_rationale=r['rationale_short'])
                writer.writerow(entry)
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, default=Path('data/submission'))
    parser.add_argument('--output', type=Path, default=Path('data/review_templates'))
    args = parser.parse_args()
    try:
        for path in create_forms(args.submission, args.output):
            print(path)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')

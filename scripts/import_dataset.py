"""Import the supplied DIVA archive from the repository root with manifest verification."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from src.paper_loader import validate_paper
from src.validation import validate_input


PAPER_IDS = ('hellaswag_pro', 'rft_generalization', 'alfarra24a')
INPUT = Path('data/submission/inputs.jsonl')
SOURCES = Path('data/submission/paper_sources.jsonl')
REFERENCE = Path('reference')


def rows(data):
    return [json.loads(line) for line in data.decode('utf-8-sig').splitlines() if line.strip()]


def merge_rows(path, incoming, key):
    existing = rows(path.read_bytes()) if path.exists() else []
    combined = {}
    for collection in (existing, incoming):
        seen = set()
        for row in collection:
            value = row[key]
            if value in seen:
                raise ValueError(f'{path}: duplicate {key} {value}')
            seen.add(value)
            if value in combined and combined[value] != row:
                raise ValueError(f'{path}: conflicting {key} {value}')
            combined[value] = row
    return list(combined.values())


def import_archive(archive):
    with ZipFile(archive) as source:
        manifest = json.loads(source.read('MANIFEST.json'))
        for name, digest in manifest['files'].items():
            if hashlib.sha256(source.read(name)).hexdigest() != digest:
                raise ValueError(f'archive checksum mismatch: {name}')
        staged = {}
        for paper_id in PAPER_IDS:
            path = Path('data/papers') / f'{paper_id}.json'
            data = source.read(path.as_posix())
            paper = json.loads(data)
            validate_paper(paper)
            if paper['paper_id'] != paper_id:
                raise ValueError(f'{path}: unexpected paper_id')
            if path.exists() and json.loads(path.read_bytes()) != paper:
                old = json.loads(path.read_bytes())
                old_ids = {b['bid'] for b in old['blocks']}
                new_ids = {b['bid'] for b in paper['blocks']}
                raise ValueError(f'{path}: article differs ({len(old_ids - new_ids)} old-only bids, '
                                 f'{len(new_ids - old_ids)} archive-only bids); inspect before replacing')
            staged[path] = data
        claims = rows(source.read(INPUT.as_posix()))
        if Counter(row['paper_id'] for row in claims) != {key: 6 for key in PAPER_IDS}:
            raise ValueError('expected six claims per paper')
        for row in claims:
            validate_input(row)
            if row['article_path'] != f"data/papers/{row['paper_id']}.json":
                raise ValueError(f"{row['instance_id']}: invalid article_path")
        for path, key, new_rows in ((INPUT, 'instance_id', claims),
                                    (SOURCES, 'paper_id', rows(source.read(SOURCES.as_posix())))):
            combined = merge_rows(path, new_rows, key)
            if not path.exists() or combined != rows(path.read_bytes()):
                staged[path] = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in combined).encode('utf-8')
        for filename in ('table_annotations_DRAFT_NOT_GOLD.jsonl', 'alfarra_sheet_to_input_alignment_DRAFT.jsonl'):
            path = REFERENCE / filename
            data = source.read(path.as_posix())
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f'{path}: existing reference differs')
            staged[path] = data

    for path, data in staged.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path not in (INPUT, SOURCES) and path.exists():
            continue
        path.write_bytes(data)

    review = REFERENCE / 'independent_review.csv'
    if not review.exists():
        columns = ('instance_id', 'paper_id', 'claim', 'article_path', 'review_note',
                   'reviewer', 'verdict', 'supporting_bids', 'pdf_pages', 'rationale', 'human_minutes')
        with review.open('x', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for row in claims:
                note = 'Сверить формулировку с оригиналом и PDF.'
                if row['instance_id'] == 'hellaswag_pro_v1_01':
                    note = 'Проверить смысл двух повторяющихся формулировок и Figure 5.'
                writer.writerow({**{k: row[k] for k in ('instance_id', 'paper_id', 'article_path')},
                                 'claim': row['claim']['text'], 'review_note': note})
    return len(claims)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    try:
        print(f'Imported or verified {import_archive(args.archive)} claims.')
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')

"""Verify the separate non-blind ChatGPT comparison from the three local archives."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from scripts.experiment import sha256
from scripts.summarize_experiment import read_jsonl, index


TTA_ALIGNMENT = {'alfarra24a_01': 1, 'alfarra24a_03': 2, 'alfarra24a_06': 4, 'alfarra24a_07': 5, 'alfarra24a_08': 6}


def rows(archive, path):
    return index([json.loads(line) for line in archive.read(path).splitlines() if line.strip()])


def comparison(directory):
    desired = index(read_jsonl(Path('data/submission/inputs.jsonl')))
    draft = index(read_jsonl(Path('reference/table_annotations_DRAFT_NOT_GOLD.jsonl')), 'mapped_instance_id')
    sources = (
        ('DIVA_Kamila_LLM.zip', 'hellaswag_pro', 'hellaswag_pro.json', 'data/submission/llm_raw.jsonl'),
        ('DIVA_Dasha_LLM.zip', 'rft_generalization', 'rft_generalization.json', 'data/submission/llm_raw.jsonl'),
        ('DIVA_Ksyusha_LLM.zip', 'alfarra24a', 'ALFARRA24A.json', 'drafts/llm_draft.jsonl'),
    )
    cases, excluded, hashes = [], [], {}
    for filename, paper_id, paper_json, pred_path in sources:
        path = directory / filename
        hashes[filename] = sha256(path.read_bytes())
        with ZipFile(path) as archive:
            source_inputs = rows(archive, 'data/submission/inputs.jsonl')
            predictions = rows(archive, pred_path)
            if source_inputs.keys() != predictions.keys():
                raise ValueError(f'{path}: archive inputs and predictions differ')
            paper = json.loads(archive.read('data/papers/' + paper_json))
            bids = {b['bid'] for b in paper['blocks']}
            for key, row in source_inputs.items():
                prediction = predictions[key]
                if set(prediction['predicted_eids']) - bids:
                    raise ValueError(f'{key}: archive prediction cites unknown bid')
                if paper_id == 'alfarra24a':
                    if key not in TTA_ALIGNMENT:
                        excluded.append(key)
                        continue
                    target = f'alfarra24a_v3_{TTA_ALIGNMENT[key]:02d}'
                else:
                    target = key
                    if row['claim']['text'] != desired[target]['claim']['text']:
                        raise ValueError(f'{key}: original wording differs')
                truth = draft[target]['verdict_table_draft']
                cases.append({'instance_id': target, 'archive_instance_id': key, 'paper_id': paper_id,
                              'archive_claim': row['claim']['text'], 'project_claim': desired[target]['claim']['text'],
                              'chatgpt_verdict': prediction['verdict'], 'draft_verdict': truth,
                              'same_verdict': prediction['verdict'] == truth,
                              'alignment': 'semantic_pair' if paper_id == 'alfarra24a' else 'exact_text',
                              'archive_name': filename})
    return {'protocol': 'Non-blind ChatGPT, separate from the Gemini experiment; draft comparison only',
            'archives_sha256': hashes, 'pairs': len(cases), 'matching': sum(r['same_verdict'] for r in cases),
            'by_paper': {paper: {'pairs': sum(r['paper_id'] == paper for r in cases),
                                 'matching': sum(r['paper_id'] == paper and r['same_verdict'] for r in cases)}
                         for _, paper, _, _ in sources},
            'draft_distribution': dict(Counter(r['draft_verdict'] for r in cases)),
            'chatgpt_distribution': dict(Counter(r['chatgpt_verdict'] for r in cases)),
            'excluded_archive_ids': excluded,
            'unpaired_project_ids': sorted(set(desired) - {r['instance_id'] for r in cases}), 'cases': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = comparison(args.archive_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f"{result['matching']}/{result['pairs']} draft verdict matches in separate ChatGPT archives")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')

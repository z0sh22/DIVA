"""Summarize saved DIVA predictions without API calls."""

import argparse
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.experiment import FILENAMES, sha256
from scripts.io_helpers import input_index
from scripts.score import LABELS, evaluate, verdict_metrics
from src.validation import validate_annotation, validate_prediction


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def index(rows, field='instance_id'):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'duplicate {field}')
    return result


def empty_retrieval_predictions(log):
    empty_ids = {ast.literal_eval(key) for key in re.findall(r'\bsrc\.agent retrieval instance_id=(.*?) '
                                                            r'bids=\[\][ \t]*$', log, re.MULTILINE)}
    events = re.findall(r'\bsrc\.agent verification instance_id=(.*?) verdict=insufficient bids=\[\] '
                        r"confidence=0\.0 issue_tags=\['evidence_missing_or_incomplete'\] rationale=([^\r\n]+)", log)
    return {ast.literal_eval(key): {'verdict': 'insufficient', 'predicted_eids': [], 'confidence': 0.0,
                                    'rationale_short': ast.literal_eval(rationale)} for key, rationale in events
            if ast.literal_eval(key) in empty_ids}


def reference_report(predictions, reference, paper_ids, *, draft):
    result = {}
    for group in ('all', *sorted(set(paper_ids.values()))):
        subset = {key: value for key, value in predictions.items() if group == 'all' or paper_ids[key] == group}
        gold = {key: reference[key] for key in subset}
        if draft:
            matrix = {g: {p: 0 for p in LABELS} for g in LABELS}
            for key, prediction in subset.items():
                matrix[gold[key]['verdict_table_draft']][prediction['verdict']] += 1
            result[group] = {'n': len(subset), 'verdict': verdict_metrics(matrix), 'evidence': None}
        else:
            result[group] = evaluate(subset, gold)
    return result


def summarize(input_path, directory, draft_path=None, gold_path=None):
    config = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    if config['inputs_sha256'] != sha256(input_path.read_bytes()):
        raise ValueError('input does not match the saved experiment configuration')
    claims, papers = input_index(input_path)
    if config['papers_sha256'] != {path: sha256(Path(path).read_bytes()) for path in papers}:
        raise ValueError('article versions do not match the saved experiment configuration')
    article_ids = {key: row['paper_id'] for key, row in claims.items()}
    bids = {key: {block['bid'] for block in papers[row['article_path']]['blocks']} for key, row in claims.items()}
    predictions = {method: index(read_jsonl(directory / filename)) for method, filename in FILENAMES.items()}
    for entries in predictions.values():
        for key, row in entries.items():
            validate_prediction(row, key, bids[key])
    paired = set(predictions['baseline']) & set(predictions['agent'])
    log_path = directory / 'pipeline.log'
    log = log_path.read_text(encoding='utf-8') if log_path.is_file() else ''
    verified = {}
    for path in (directory / 'stages').glob('verification-*.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        key = data['instance_id']
        if key in verified:
            raise ValueError(f'duplicate Verification stage for {key}')
        verified[key] = data['response']
    empty = empty_retrieval_predictions(log)
    verified = {**empty, **verified}
    amendments = {key: (verified[key], agent) for key, agent in predictions['agent'].items() if key in verified}
    changed = {key for key, (before, after) in amendments.items() if before['verdict'] != after['verdict']}
    csv_rows = []
    for key, claim in claims.items():
        case = {'instance_id': key, 'paper_id': claim['paper_id'], 'claim': claim['claim']['text'],
                'verification_origin': ('empty_retrieval' if key in empty else 'llm') if key in verified else None}
        for stage, source in [('baseline', predictions['baseline']), ('verification', verified),
                              ('agent', predictions['agent'])]:
            row = source.get(key)
            for field in ('verdict', 'predicted_eids', 'confidence', 'rationale_short'):
                case[f'{stage}_{field}'] = row[field] if row is not None else None
        csv_rows.append(case)

    calls = read_jsonl(directory / 'calls.jsonl')
    claim_events = read_jsonl(directory / 'claims.jsonl')
    retries = re.findall(r'\bllm_retry .*?\bstage=(\S+) attempt=\d+ reason=([^\r\n]+)', log)
    prompt_log = re.findall(r'\bllm_request .*?\bstage=(\S+) .*?\bprompt_bytes=(\d+)', log)
    prompts = {stage: [int(size) for name, size in prompt_log if name == stage]
               for stage in ('baseline', 'verification', 'self_check')}
    operations = {}
    for method, stages in [('baseline', {'baseline'}), ('agent', {'verification', 'self_check'})]:
        entries = [row for row in calls if row['stage'] in stages]
        usage = [row['usage'] for row in entries if row.get('usage')]
        times = [row['elapsed_s'] for row in claim_events if row['method'] == method and row['status'] == 'ok']
        tokens = {field: sum(row[field] for row in usage if field in row) if any(field in row for row in usage) else None
                  for field in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
        errors = Counter(row['error'] for row in entries if row['status'] == 'error')
        retry_errors = Counter(reason for stage, reason in retries if stage in stages)
        operations[method] = {
            'completed': len(predictions[method]), 'coverage': len(predictions[method]) / len(claims),
            'requests': sum(row['attempts'] for row in entries), 'recorded_failed_calls': sum(errors.values()),
            'errors': dict(errors), 'retry_errors': dict(retry_errors),
            'token_usage': tokens, 'calls_with_usage': len(usage),
            'mean_elapsed_s': mean(times) if times else None, 'claims_with_elapsed_time': len(times),
        }

    paired_complete = len(paired) == len(claims)
    quality = {}
    for mode, source_path in [('draft', draft_path), ('gold', gold_path)]:
        if source_path is None or not paired_complete:
            continue
        reference = index(read_jsonl(source_path), 'mapped_instance_id' if mode == 'draft' else 'instance_id')
        if set(reference) != set(claims):
            raise ValueError(f'{source_path}: reference IDs must match the input IDs')
        if mode == 'draft':
            if any(row['status'] != 'table_draft_not_gold' for row in reference.values()):
                raise ValueError('draft must be explicitly marked table_draft_not_gold')
        else:
            for key, row in reference.items():
                validate_annotation(row, key, bids[key])
        quality[mode] = {method: reference_report(rows, reference, article_ids, draft=mode == 'draft')
                         for method, rows in predictions.items()}
        if mode == 'gold':
            quality[mode]['self_check_effect'] = {
                'helpful': sum(before['verdict'] != reference[key]['verdict'] == after['verdict']
                               for key, (before, after) in amendments.items()),
                'harmful': sum(before['verdict'] == reference[key]['verdict'] != after['verdict']
                               for key, (before, after) in amendments.items()),
            }
        if mode == 'draft':
            quality[mode]['self_check_agreement'] = {
                'n': len(amendments),
                'verification_matches': sum(pair[0]['verdict'] == reference[key]['verdict_table_draft']
                                            for key, pair in amendments.items()),
                'final_matches': sum(pair[1]['verdict'] == reference[key]['verdict_table_draft']
                                     for key, pair in amendments.items()),
            }
            for case in csv_rows:
                case['draft_verdict'] = reference[case['instance_id']]['verdict_table_draft']

    return {'configured_model': config['model'],
            'reported_models': sorted({row['reported_model'] for row in calls if row.get('reported_model')}),
            'claims': len(claims), 'paired': len(paired), 'operations': operations,
            'prompt_utf8_bytes': {stage: {'min': min(sizes), 'max': max(sizes)} if sizes else None
                                  for stage, sizes in prompts.items()},
            'empty_retrieval_ids': sorted(empty),
            'self_check': {'paired_stages': len(amendments), 'verdict_changes': len(changed),
                           'changed_ids': sorted(changed),
                           'evidence_changes': sum(set(a['predicted_eids']) != set(b['predicted_eids'])
                                                   for a, b in amendments.values())},
            'quality': quality}, csv_rows


def save_figures(destination, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ('#4867a3', '#15827c')
    source = []

    def save(figure, name):
        figure.savefig(destination / f'{name}.png', dpi=180, bbox_inches='tight')
        figure.savefig(destination / f'{name}.svg', bbox_inches='tight')
        plt.close(figure)

    def bars(name, title, labels, values, ylabel, limit=None):
        points = [(label, value) for label, value in zip(labels, values) if value is not None]
        if not points:
            return
        labels, values = zip(*points)
        horizontal = max(map(len, labels)) > 32
        size = (9, 3.6) if horizontal else (max(5, 1.15 * len(labels)), 3.6)
        figure, axis = plt.subplots(figsize=size, layout='constrained')
        plot = axis.barh if horizontal else axis.bar
        rectangles = plot(labels, values, color=[colors[i % 2] for i in range(len(values))])
        axis.set_title(title)
        if horizontal:
            axis.set(xlabel=ylabel, xlim=(0, max(values) * 1.18 or 1))
            axis.invert_yaxis()
        else:
            axis.set_ylabel(ylabel)
            if limit is not None:
                axis.set_ylim(0, limit)
            axis.tick_params(axis='x', labelrotation=15 if len(labels) > 2 else 0)
        axis.bar_label(rectangles, fmt='%.3g', padding=3)
        axis.spines[['top', 'right']].set_visible(False)
        save(figure, name)
        source.extend((name, label, value) for label, value in points)

    methods = ('baseline', 'agent')
    names = ('Baseline', 'DIVA')
    ops = report['operations']
    if any(ops[m]['requests'] for m in methods):
        bars('coverage', 'Experiment coverage', names, [ops[m]['coverage'] for m in methods], 'Fraction', 1.1)
        bars('requests', 'API request attempts', names, [ops[m]['requests'] for m in methods], 'Requests')
        bars('runtime', 'Mean elapsed time per completed claim', names,
             [ops[m]['mean_elapsed_s'] for m in methods], 'Seconds')
        if any(ops[m]['token_usage']['total_tokens'] is not None for m in methods):
            bars('tokens', 'Reported API token usage', names,
                 [ops[m]['token_usage']['total_tokens'] for m in methods], 'Tokens')
        error_points = [(f'{m}: {message}', count) for m in methods
                        for message, count in (Counter(ops[m]['errors']) + Counter(ops[m]['retry_errors'])).items()]
        if error_points and len(error_points) <= 6:
            label, count = zip(*error_points)
            bars('errors', 'Request errors and invalid responses', label, count, 'Errors')
    check = report['self_check']
    if check['paired_stages']:
        bars('self_check', 'Verification to Self-check', ('Changed verdict', 'Unchanged verdict'),
             (check['verdict_changes'], check['paired_stages'] - check['verdict_changes']), 'Claims')

    for mode, metrics in report['quality'].items():
        title = 'Draft agreement' if mode == 'draft' else 'Independently reviewed gold'
        for key, label in [('accuracy', 'Verdict agreement'), ('macro_f1_four_classes', 'Macro-F1')]:
            bars(f'{mode}_{key}', f'{title}: {label}', names,
                 [metrics[m]['all']['verdict'][key] for m in methods], 'Score', 1.1)
        papers = [name for name in metrics['baseline'] if name != 'all']
        paper_labels = {'alfarra24a': 'Alfarra et al.', 'hellaswag_pro': 'HellaSwag-Pro',
                        'rft_generalization': 'RFT Generalization'}
        points = [(paper_labels.get(paper, paper) + '\n' + label, metrics[m][paper]['verdict']['accuracy'])
                  for paper in papers for m, label in zip(methods, names)]
        bars(f'{mode}_papers', f'{title}: agreement by paper', *zip(*points), 'Score', 1.1)
        if mode == 'gold':
            points = [(f'{label}\n{key}', metrics[m]['all']['evidence'][key])
                      for key in ('precision', 'recall', 'f1') for m, label in zip(methods, names)]
            bars('gold_evidence', 'Evidence overlap on reviewed block IDs', *zip(*points), 'Score', 1.1)
        for method, label in zip(methods, names):
            matrix = metrics[method]['all']['verdict']['confusion_matrix']
            values = [[matrix[g][p] for p in LABELS] for g in LABELS]
            figure, axis = plt.subplots(figsize=(6, 4), layout='constrained')
            axis.imshow(values, cmap='Blues')
            axis.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS,
                     xlabel='Predicted verdict', ylabel='Reference verdict', title=f'{title}: {label}')
            axis.tick_params(axis='x', labelrotation=20)
            name = f'{mode}_confusion_{method}'
            for i, g in enumerate(LABELS):
                for j, p in enumerate(LABELS):
                    axis.text(j, i, values[i][j], ha='center', va='center',
                              color='white' if values[i][j] > max(map(max, values)) / 2 else 'black')
                    source.append((name, f'{g}/{p}', values[i][j]))
            save(figure, name)

    if source:
        with (destination / 'plot_data.csv').open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('figure', 'series', 'value'))
            writer.writerows(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, default=Path('data/submission/inputs.jsonl'))
    parser.add_argument('--draft', type=Path)
    parser.add_argument('--gold', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    try:
        summary, cases = summarize(args.input, args.run_dir, args.draft, args.gold)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                                  encoding='utf-8')
        with (args.output / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
        if args.plots:
            save_figures(args.output, summary)
        print(f"Coverage: {summary['paired']}/{summary['claims']} paired")
    except (ImportError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')

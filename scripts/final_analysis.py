"""Recompute final DIVA tables from frozen experiment runs without calling an API."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from scripts.check_submission import check as check_submission
from scripts.experiment import sha256
from scripts.io_helpers import input_index, read_rows
from scripts.robustness import validate_manifest_review_updates
from scripts.run_robustness import TRANSFORMATIONS, validate_variants
from scripts.score import LABELS, correction_summary, evaluate, verdict_metrics
from scripts.summarize_experiment import read_jsonl, index, summarize
from src.validation import validate_prediction


INPUTS = Path('data/submission/inputs.jsonl')
DRAFT = Path('reference/table_annotations_DRAFT_NOT_GOLD.jsonl')
AUDIT = Path('reports/audit/DIVA_ai_audit_18_claims.csv')


def mean_or_none(values):
    values = list(values)
    return mean(values) if values else None


def divide(count, total):
    return count / total if total else None


def evidence_overlap(pairs):
    tp = fp = fn = 0
    for prediction, reference in pairs:
        tp += len(prediction & reference)
        fp += len(prediction - reference)
        fn += len(reference - prediction)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': divide(tp, tp + fp),
            'recall': divide(tp, tp + fn), 'f1': divide(2 * tp, 2 * tp + fp + fn)}


def transitions(cases, reference):
    before = Counter(row['verification_verdict'] for row in cases)
    after = Counter(row['agent_verdict'] for row in cases)
    outcomes = Counter()
    details = []
    for row in cases:
        key = row['instance_id']
        v, a, r = row['verification_verdict'], row['agent_verdict'], reference[key]
        if v == a:
            category = 'unchanged_matching' if a == r else 'unchanged_nonmatching'
        else:
            category = 'towards_reference' if a == r else 'away_from_reference' if v == r else 'changed_still_nonmatching'
        outcomes[category] += 1
        details.append({'instance_id': key, 'before': v, 'after': a, 'reference': r, 'category': category})
    return {'categories': {k: outcomes[k] for k in ('towards_reference', 'away_from_reference',
            'changed_still_nonmatching', 'unchanged_matching', 'unchanged_nonmatching')},
            'distribution_verification': {label: before[label] for label in LABELS},
            'distribution_self_check': {label: after[label] for label in LABELS}, 'cases': details}


def read_audit(path, inputs, papers):
    with path.open(encoding='utf-8-sig', newline='') as file:
        audit = index(list(csv.DictReader(file)))
    if set(audit) != set(inputs):
        raise ValueError('AI audit IDs differ from original inputs')
    for key, row in audit.items():
        original = inputs[key]
        if (row['paper_id'] != original['paper_id'] or row['claim'] != original['claim']['text']
                or row['reviewer_name'] != 'AI_AUDIT' or row['human_review_minutes']
                or row['status'] not in ('AI_AUDITED', 'NEEDS_HUMAN_REVIEW')
                or row['reviewer_verdict'] not in LABELS):
            raise ValueError(f'{key}: invalid audit provenance or changed claim')
        refs = {item.strip() for item in row['verified_evidence_bids'].split(',') if item.strip()}
        if refs - {b['bid'] for b in papers[original['article_path']]['blocks']}:
            raise ValueError(f'{key}: AI audit cites unknown bid')
        row['bids'] = refs
    return audit


def main_report(main_dir):
    main, cases = summarize(INPUTS, main_dir, DRAFT)
    inputs, papers = input_index(INPUTS)
    audit = read_audit(AUDIT, inputs, papers)
    draft = index(read_jsonl(DRAFT), 'mapped_instance_id')
    for file in ('llm_raw.jsonl', 'agent_raw.jsonl'):
        if (main_dir / file).read_bytes() != (INPUTS.parent / file).read_bytes():
            raise ValueError(f'{file}: submission copy differs from the original run')
    main['raw_sha256'] = {file: sha256((main_dir / file).read_bytes()) for file in ('llm_raw.jsonl', 'agent_raw.jsonl')}
    main['human_gold_evidence'] = None
    main['audit'] = {'sha256': sha256(AUDIT.read_bytes()), 'status_counts': dict(Counter(r['status'] for r in audit.values())),
                     'verdict_counts': dict(Counter(r['reviewer_verdict'] for r in audit.values())),
                     'draft_disagreements': [key for key, row in audit.items()
                                             if row['reviewer_verdict'] != draft[key]['verdict_table_draft']]}
    main['self_check_by_reference'] = {
        'draft': transitions(cases, {key: row['verdict_table_draft'] for key, row in draft.items()}),
        'ai_audit': transitions(cases, {key: row['reviewer_verdict'] for key, row in audit.items()}),
    }
    main['ai_audit_agreement'] = {}
    groups = ('all', *sorted({row['paper_id'] for row in cases}))
    for method in ('baseline', 'verification', 'agent'):
        measurements = {}
        for group in groups:
            subset = [row for row in cases if group in ('all', row['paper_id'])]
            matrix = {g: {v: 0 for v in LABELS} for g in LABELS}
            for row in subset:
                matrix[audit[row['instance_id']]['reviewer_verdict']][row[method + '_verdict']] += 1
            measured = [row for row in subset if audit[row['instance_id']]['status'] == 'AI_AUDITED']
            overlap = [(set(row[method + '_predicted_eids']), audit[row['instance_id']]['bids']) for row in measured]
            measurements[group] = {'n': len(subset), 'verdict': verdict_metrics(matrix),
                                  'ai_evidence_proxy': {'n': len(overlap), **evidence_overlap(overlap)} if overlap else None}
        main['ai_audit_agreement'][method] = measurements
    context = {}
    for key, fraction in re.findall(r'baseline_context instance_id=\x27([^\x27]+)\x27 .*?text_fraction=([0-9.]+)',
                                    (main_dir / 'pipeline.log').read_text(encoding='utf-8')):
        context[key] = float(fraction)
    main['baseline_text_fraction'] = {group: {'min': min(values), 'max': max(values)} for group in groups
        if (values := [fraction for key, fraction in context.items() if group in ('all', inputs[key]['paper_id'])])}
    return main, cases


def calls_by_claim(directory, *, exclude_baseline):
    result = {}
    for row in read_jsonl(directory / 'calls.jsonl'):
        if exclude_baseline and row['stage'] == 'baseline':
            continue
        result.setdefault(row['instance_id'], []).append(row)
    return result


def api_summary(calls, ids):
    records = [row for key in ids for row in calls.get(key, [])]
    usage = [row['usage']['total_tokens'] for row in records if row.get('usage') and 'total_tokens' in row['usage']]
    errors = Counter(row['error'] for row in records if row['status'] == 'error')
    invalid = sum(count for text, count in errors.items() if 'response failed' in text or 'invalid JSON' in text)
    return {'requests': sum(row['attempts'] for row in records), 'stage_calls': len(records), 'errors': dict(errors),
            'invalid_responses': invalid, 'invalid_response_rate_per_stage_call': divide(invalid, len(records)),
            'responses_with_tokens': len(usage), 'tokens': sum(usage) if usage else None}


def robustness_report(main_dir, run_dir, variant_dir):
    config = json.loads((run_dir / 'configuration.json').read_bytes())
    manifest_path = variant_dir / 'manifest.jsonl'
    manifest = read_jsonl(manifest_path)
    originals, papers = input_index(INPUTS)
    variants, variant_papers = input_index(variant_dir / 'inputs.jsonl')
    validate_variants(originals, papers, variants, variant_papers, manifest)
    if config['manifest_sha256'] != sha256(manifest_path.read_bytes()):
        with ZipFile('logs/DIVA_final_evidence.zip') as archive:
            as_run = archive.read('data/robustness/manifest.jsonl')
        if config['manifest_sha256'] != sha256(as_run):
            raise ValueError('archived robustness manifest differs from run configuration')
        validate_manifest_review_updates([json.loads(line) for line in as_run.splitlines() if line.strip()], manifest)
    original_path = main_dir / 'agent_raw.jsonl'
    if (config['main_agent_predictions_sha256'] != sha256(original_path.read_bytes())
            or config['inputs_sha256'] != sha256((variant_dir / 'inputs.jsonl').read_bytes())
            or config['papers_sha256'] != {p: sha256(Path(p).read_bytes()) for p in variant_papers}):
        raise ValueError('robustness artifacts differ from run configuration')
    previous, predictions = index(read_jsonl(original_path)), index(read_jsonl(run_dir / 'agent_raw.jsonl'))
    for key, row in predictions.items():
        validate_prediction(row, key, {b['bid'] for b in variant_papers[variants[key]['article_path']]['blocks']})
    original_calls = calls_by_claim(main_dir, exclude_baseline=True)
    variant_calls = calls_by_claim(run_dir, exclude_baseline=False)
    time_by_id = {row['instance_id']: row['elapsed_s'] for row in read_jsonl(run_dir / 'claims.jsonl') if row['status'] == 'ok'}
    cases = []
    for item in manifest:
        key, vid = item['source_instance_id'], item['variant_instance_id']
        raw, result = previous[key], predictions.get(vid)
        cases.append({**item, 'paper_id': originals[key]['paper_id'], 'original_claim': originals[key]['claim']['text'],
                      'variant_claim': variants[vid]['claim']['text'], 'original_verdict': raw['verdict'],
                      'variant_verdict': result['verdict'] if result else None, 'original_bids': raw['predicted_eids'],
                      'variant_bids': result['predicted_eids'] if result else None,
                      'verdict_same': raw['verdict'] == result['verdict'] if result else None,
                      'evidence_same': set(raw['predicted_eids']) == set(result['predicted_eids']) if result else None,
                      'original_confidence': raw['confidence'], 'variant_confidence': result['confidence'] if result else None,
                      'confidence_delta': result['confidence'] - raw['confidence'] if result else None,
                      'elapsed_s': time_by_id.get(vid), 'original_rationale': raw['rationale_short'],
                      'variant_rationale': result['rationale_short'] if result else None})
    groups = {}
    for kind in TRANSFORMATIONS:
        selected = [row for row in cases if row['transformation'] == kind]
        usable = [row for row in selected if row['variant_verdict'] is not None]
        original_api = api_summary(original_calls, [row['source_instance_id'] for row in usable])
        variant_api = api_summary(variant_calls, [row['variant_instance_id'] for row in selected])
        variant_paired = api_summary(variant_calls, [row['variant_instance_id'] for row in usable])
        verdicts = sum(row['verdict_same'] for row in usable)
        eids = sum(row['evidence_same'] for row in usable)
        groups[kind] = {'planned': len(selected), 'paired': len(usable), 'verdict_same': verdicts,
                        'verdict_stability': divide(verdicts, len(usable)), 'evidence_same': eids,
                        'evidence_stability': divide(eids, len(usable)),
                        'confidence_changed': sum(row['confidence_delta'] != 0 for row in usable),
                        'mean_confidence_delta': mean_or_none(row['confidence_delta'] for row in usable),
                        'mean_absolute_confidence_delta': mean_or_none(abs(row['confidence_delta']) for row in usable),
                        'mean_elapsed_s': mean_or_none(row['elapsed_s'] for row in usable if row['elapsed_s'] is not None),
                        'original_paired_api': original_api, 'variant_paired_api': variant_paired, 'variant_all_api': variant_api,
                        'paired_token_delta': (variant_paired['tokens'] - original_api['tokens']
                                               if variant_paired['tokens'] is not None and original_api['tokens'] is not None else None),
                        'accuracy_before_after': None}
    return {'model': config['model'], 'paired_predictions': len(predictions), 'planned': len(manifest),
            'human_checked': sum(r['semantic_equivalence_checked'] is True for r in manifest),
            'groups': groups}, cases


def final_scores(predictions, gold):
    report = evaluate(predictions, gold)
    verdict = report['verdict']
    for metric in ('precision', 'recall'):
        verdict[f'macro_{metric}_four_classes'] = mean(row[metric] or 0 for row in verdict['per_class'].values())
    evidence = report['evidence']
    pairs = [(set(row['predicted_eids']), set(row['gold_eids'])) for row in report['cases']]
    overlaps = [evidence_overlap([pair]) for pair in pairs]
    evidence['macro_by_claim'] = {}
    for metric in ('precision', 'recall', 'f1'):
        values = [row[metric] for row in overlaps if row[metric] is not None]
        evidence['macro_by_claim'][metric] = {'value': mean_or_none(values), 'n': len(values)}
    matched = sum(predicted == reference for predicted, reference in pairs)
    evidence['exact_match'] = {'count': matched, 'rate': divide(matched, len(pairs))}
    return report


def correction_log_disagreements(corrected, raw):
    disagreements = []
    for key, row in corrected.items():
        original = raw[key]
        expected = set()
        if row['verdict'] != original['verdict']:
            expected.add(f'verdict: {original["verdict"]} -> {row["verdict"]}')
        before, after = original['predicted_eids'], row['supporting_eids']
        if set(before) != set(after):
            expected.add(f'supporting_eids: {",".join(before) or "none"} -> {",".join(after) or "none"}')
        if expected != set(row['changes_from_raw']):
            disagreements.append({'instance_id': key, 'expected': sorted(expected), 'recorded': row['changes_from_raw']})
    return disagreements


def final_robustness(robust, cases, gold):
    groups = {}
    for kind, stability in robust['groups'].items():
        paired = [row for row in cases if row['transformation'] == kind and row['variant_verdict'] is not None]

        def score(stage):
            predictions = {row['source_instance_id']: {'verdict': row[f'{stage}_verdict'],
                           'predicted_eids': row[f'{stage}_bids']} for row in paired}
            return final_scores(predictions, {key: gold[key] for key in predictions})

        original, variant = score('original'), score('variant')
        groups[kind] = {'paired': len(paired), 'verdict_same': stability['verdict_same'],
                        'evidence_same': stability['evidence_same'],
                        'human_checked': sum(row['semantic_equivalence_checked'] for row in paired),
                        'original': original, 'variant': variant,
                        'accuracy_delta': variant['verdict']['accuracy'] - original['verdict']['accuracy'],
                        'evidence_micro_f1_delta': (variant['evidence']['f1'] - original['evidence']['f1']
                            if variant['evidence']['f1'] is not None and original['evidence']['f1'] is not None else None)}
    return groups


def final_reference_report(cases, robust, robust_cases):
    submission = INPUTS.parent
    validation = check_submission(submission)
    if not validation['ok']:
        raise ValueError('\n'.join(validation['issues']))
    human = {method: read_rows(submission / f'{method}.jsonl') for method in
             ('manual', 'llm_corrected', 'agent_corrected', 'final_annotations', 'reviews')}
    gold = human['final_annotations']
    inputs = read_rows(INPUTS)
    paper_ids = sorted({row['paper_id'] for row in inputs.values()})
    groups = {paper: [key for key, row in inputs.items() if row['paper_id'] == paper] for paper in paper_ids}
    groups = {'all': list(inputs), **groups}
    output = {'reference': (submission / 'final_annotations.jsonl').as_posix(),
              'annotation_sha256': {method: sha256((submission / f'{method}.jsonl').read_bytes()) for method in human},
              'human_time_provenance': 'retrospective estimates by participants; no timer',
              'mean_minutes': {}, 'metrics': {}}
    output['review_checks'] = {
        'manual_without_draft_status': [key for key, row in human['manual'].items() if row['review_status'] != 'draft'],
        'reviews_with_initial_disagreement': [key for key, row in human['reviews'].items() if not row['agreed']],
        'final_differs_from_manual_verdict': [key for key, row in gold.items() if row['verdict'] != human['manual'][key]['verdict']],
        'final_differs_from_manual_evidence': [key for key, row in gold.items()
                                              if set(row['supporting_eids']) != set(human['manual'][key]['supporting_eids'])],
        'final_differs_from_structured_review_suggestion': [key for key, row in human['reviews'].items()
            if ('suggested_verdict' in row and row['suggested_verdict'] != gold[key]['verdict'])
            or ('suggested_eids' in row and set(row['suggested_eids']) != set(gold[key]['supporting_eids']))],
    }
    for method in ('llm', 'agent'):
        raw = read_rows(submission / f'{method}_raw.jsonl')
        corrected = human[f'{method}_corrected']
        by_paper = {}
        for group, keys in groups.items():
            rows = {key: raw[key] for key in keys}
            report = final_scores(rows, {key: gold[key] for key in keys})
            if group != 'all':
                del report['cases']
            times = [corrected[key]['human_minutes'] for key in keys]
            report['human_corrections'] = {**correction_summary({key: corrected[key] for key in keys}, rows),
                                          'min_human_minutes': min(times), 'max_human_minutes': max(times)}
            by_paper[group] = report
        output['metrics'][method] = {'by_paper': by_paper, 'correction_log_disagreements': correction_log_disagreements(corrected, raw)}
    for method in ('manual', 'llm_corrected', 'agent_corrected', 'final_annotations'):
        output['mean_minutes'][method] = {group: mean(human[method][key]['human_minutes'] for key in keys)
                                          for group, keys in groups.items()}
    means = output['mean_minutes']
    baseline, agent = means['llm_corrected']['all'], means['agent_corrected']['all']
    output['estimated_relative_review_time_reduction'] = divide(baseline - agent, baseline)
    output['self_check'] = transitions(cases, {key: row['verdict'] for key, row in gold.items()})
    if robust is not None:
        output['robustness'] = final_robustness(robust, robust_cases, gold)
    return output


def write_table(path, rows, *, lineterminator='\r\n'):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys, lineterminator=lineterminator)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)


def plots(output, main, robust):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'diva-final-analysis'
    import matplotlib.pyplot as plt
    colors = ('#38639c', '#168371')
    data = []

    def grouped(name, title, labels, series, limit):
        fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
        for j, (label, values) in enumerate(series):
            idx = [i for i, v in enumerate(values) if v is not None]
            bars = ax.bar([i + (j - .5) * .32 for i in idx], [values[i] for i in idx], width=.32,
                          color=colors[j], label=label)
            ax.bar_label(bars, fmt='%.3g', padding=3)
            data.extend(dict(figure=name, category=labels[i], series=label, value=values[i]) for i in idx)
        ax.set(title=title, xticks=list(range(len(labels))), xticklabels=labels, ylim=(0, limit))
        ax.legend(loc='upper right', frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight')
        svg = output / f'{name}.svg'
        fig.savefig(svg, bbox_inches='tight', metadata={'Date': None})
        svg.write_bytes(('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines()) + '\n').encode('utf-8'))
        plt.close(fig)

    checks = main['self_check_by_reference']['draft']
    grouped('self_check_distribution', 'Reported verdict distribution by stage', LABELS,
            [('Verification', list(checks['distribution_verification'].values())),
             ('Self-check', list(checks['distribution_self_check'].values()))], 18)
    for name, section in (('draft', main['quality']['draft']), ('ai_audit', main['ai_audit_agreement'])):
        title = 'Draft agreement' if name == 'draft' else 'AI audit agreement (exploratory)'
        grouped(f'{name}_comparison', title, ('Verdict agreement', 'Macro-F1'),
                [(label, [section[key]['all']['verdict'][field] for field in ('accuracy', 'macro_f1_four_classes')])
                 for key, label in (('baseline', 'Baseline'), ('agent', 'DIVA'))], 1.12)
    if robust and robust['paired_predictions']:
        groups = robust['groups']
        grouped('robustness_stability', 'Robustness on paired variants', ('Claim paraphrase', 'Article format'),
                [('Same verdict', [g['verdict_stability'] for g in groups.values()]),
                 ('Exact same evidence IDs', [g['evidence_stability'] for g in groups.values()])], 1.17)
    if data:
        write_table(output / 'plot_data.csv', data)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main-run', type=Path, required=True)
    p.add_argument('--robustness-run', type=Path)
    p.add_argument('--variants', type=Path, default=Path('data/robustness'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plots', action='store_true')
    p.add_argument('--final-annotations', action='store_true', help='also score against the submitted human annotations')
    args = p.parse_args()
    try:
        main, cases = main_report(args.main_run)
        robust, robust_cases = robustness_report(args.main_run, args.robustness_run, args.variants) if args.robustness_run else (None, [])
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'main_metrics.json').write_text(json.dumps(main, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        write_table(args.output / 'main_cases.csv', cases)
        if robust is not None:
            (args.output / 'robustness_metrics.json').write_text(
                json.dumps(robust, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
            write_table(args.output / 'robustness_cases.csv', robust_cases, lineterminator='\n')
        if args.final_annotations:
            if robust is not None and (args.robustness_run / 'agent_raw.jsonl').read_bytes() != (args.variants / 'predictions.jsonl').read_bytes():
                raise ValueError('robustness predictions differ from the original run')
            final = final_reference_report(cases, robust, robust_cases)
            (args.output / 'final_annotations_metrics.json').write_text(
                json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
        if args.plots:
            plots(args.output, main, robust)
    except (OSError, KeyError, ValueError) as exc:
        p.exit(1, f'{exc}\n')


if __name__ == '__main__':
    cli()

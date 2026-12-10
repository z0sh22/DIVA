"""Evaluate baseline/agent predictions against independently agreed annotations.

Only run after human review: `final_annotations.jsonl` is the gold standard.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.io_helpers import read_rows

LABELS = ('warranted', 'overclaimed', 'contradicted', 'insufficient')


def _ratio(a, b):
    return a / b if b else None


def verdict_metrics(matrix):
    n = sum(sum(row.values()) for row in matrix.values())
    per_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[x][label] for x in LABELS if x != label)
        fn = sum(matrix[label][x] for x in LABELS if x != label)
        per_class[label] = {'support': sum(matrix[label].values()), 'precision': _ratio(tp, tp + fp),
                            'recall': _ratio(tp, tp + fn), 'f1': _ratio(2 * tp, 2 * tp + fp + fn) or 0.0,
                            'tp': tp, 'fp': fp, 'fn': fn}
    correct = sum(matrix[label][label] for label in LABELS)
    return {'accuracy': _ratio(correct, n), 'correct': correct,
            'macro_f1_four_classes': sum(v['f1'] for v in per_class.values()) / 4,
            'labels': list(LABELS), 'per_class': per_class, 'confusion_matrix': matrix}


def evaluate(predictions, gold):
    if not predictions or not gold:
        raise ValueError('predictions and gold must be nonempty')
    if set(predictions) != set(gold):
        missing = sorted(set(gold) - set(predictions))
        extra = sorted(set(predictions) - set(gold))
        raise ValueError(f'instance_id mismatch: missing={missing}, extra={extra}')
    matrix = {g: {p: 0 for p in LABELS} for g in LABELS}
    evidence = {'tp': 0, 'fp': 0, 'fn': 0}
    cases = []
    for key in sorted(gold):
        p, g = predictions[key], gold[key]
        if g.get('method') != 'final' or g.get('review_status') not in ('agreed', 'resolved'):
            raise ValueError(f'{key}: gold must be independently agreed final annotation')
        true, pred = g['verdict'], p['verdict']
        if true not in LABELS or pred not in LABELS:
            raise ValueError(f'{key}: invalid verdict')
        matrix[true][pred] += 1
        pe, ge = set(p['predicted_eids']), set(g['supporting_eids'])
        tp, fp, fn = len(pe & ge), len(pe - ge), len(ge - pe)
        evidence['tp'] += tp
        evidence['fp'] += fp
        evidence['fn'] += fn
        cases.append({'instance_id': key, 'gold_verdict': true, 'predicted_verdict': pred,
                      'verdict_correct': true == pred, 'gold_eids': sorted(ge),
                      'predicted_eids': sorted(pe), 'evidence_tp': tp, 'evidence_fp': fp, 'evidence_fn': fn})
    n = len(cases)
    e = evidence
    ep, er = _ratio(e['tp'], e['tp'] + e['fp']), _ratio(e['tp'], e['tp'] + e['fn'])
    ef1 = _ratio(2 * e['tp'], 2 * e['tp'] + e['fp'] + e['fn'])
    return {
        'n': n, 'verdict': verdict_metrics(matrix),
        'evidence': {'aggregation': 'micro_by_bid', 'tp': e['tp'], 'fp': e['fp'], 'fn': e['fn'],
                     'precision': ep, 'recall': er,
                     'f1': ef1,
                     'note': 'null means undefined because the denominator is zero; empty evidence is not silently scored as perfect'},
        'cases': cases,
    }


def correction_summary(corrected, raw):
    if set(corrected) != set(raw):
        raise ValueError('corrected and raw instance_id sets differ')
    times = []
    verdict_changes = evidence_changes = any_changes = 0
    for key, r in raw.items():
        c = corrected[key]
        if c['method'] not in ('llm_corrected', 'agent_corrected'):
            raise ValueError(f'{key}: incorrect correction method')
        minutes = c['human_minutes']
        if type(minutes) not in (int, float) or not math.isfinite(minutes) or minutes < 0:
            raise ValueError(f'{key}: human_minutes must be a finite nonnegative number')
        times.append(minutes)
        verdict_changed = c['verdict'] != r['verdict']
        evidence_changed = set(c['supporting_eids']) != set(r['predicted_eids'])
        verdict_changes += verdict_changed
        evidence_changes += evidence_changed
        any_changes += verdict_changed or evidence_changed
    return {'n': len(times), 'verdicts_corrected': verdict_changes,
            'evidence_sets_corrected': evidence_changes,
            'claims_corrected': any_changes,
            'verdict_correction_rate': _ratio(verdict_changes, len(times)),
            'evidence_correction_rate': _ratio(evidence_changes, len(times)),
            'human_correction_rate': _ratio(any_changes, len(times)),
            'mean_human_minutes': sum(times) / len(times) if times else None,
            'total_human_minutes': sum(times)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gold', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--agent', type=Path)
    p.add_argument('--baseline-corrected', type=Path)
    p.add_argument('--agent-corrected', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if not (args.baseline or args.agent):
        p.error('provide --baseline and/or --agent')
    try:
        gold = read_rows(args.gold)
        result = {'gold_path': str(args.gold), 'metrics': {}}
        for name, source, corrected in (('baseline', args.baseline, args.baseline_corrected),
                                        ('agent', args.agent, args.agent_corrected)):
            if source:
                rows = read_rows(source)
                report = evaluate(rows, gold)
                if corrected:
                    report['human_corrections'] = correction_summary(read_rows(corrected), rows)
                result['metrics'][name] = report
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        for method, report in result['metrics'].items():
            v, e = report['verdict'], report['evidence']
            print(f'{method}: {v["correct"]}/{report["n"]} correct; accuracy={v["accuracy"]:.3f}; '
                  f'macro-F1={v["macro_f1_four_classes"]:.3f}; evidence P={e["precision"]}, R={e["recall"]}')
        print(f'Saved: {args.output}')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

"""Prepare paired robustness inputs and score predictions; run from repo root."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate import read_rows, input_index
from src.validation import validate_annotation, validate_prediction


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows), encoding='utf-8')


def prepare(inputs, edits, output):
    original, papers = input_index(inputs)
    edits = read_rows(edits)
    if len(edits) < 8:
        raise ValueError('select at least 8 claims')
    variants, manifest = [], []
    for key, edit in edits.items():
        if key not in original or edit.get('semantic_equivalence_checked') is not True or not str(edit.get('checked_by','')).strip():
            raise ValueError(f'{key}: original and independent semantic approval required')
        row = original[key]
        text = edit['paraphrase']
        if not isinstance(text, str) or not text.strip() or text == row['claim']['text']:
            raise ValueError(f'{key}: supply a changed nonempty paraphrase')
        for transform in ('claim_paraphrase', 'article_format'):
            variant = copy.deepcopy(row)
            variant['instance_id'] = key + '__' + transform
            if transform == 'claim_paraphrase':
                variant['claim']['text'] = text
            else:
                paper = copy.deepcopy(papers[row['article_path']])
                # Add whitespace only; keep every original character and block ID.
                for block in paper['blocks']:
                    block['text'] = '\n' + block['text'] + '\n'
                import hashlib
                name = hashlib.sha256(row['article_path'].encode()).hexdigest()[:16] + '_format.json'
                path = output / 'papers' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding='utf-8')
                variant['article_path'] = str(path)
            variants.append(variant)
            manifest.append({'source_instance_id':key,'variant_instance_id':variant['instance_id'], 'transformation':transform,'semantic_equivalence_checked':True,'checked_by':edit['checked_by']})
    ids = [v['instance_id'] for v in variants]
    if len(set(ids)) != len(ids) or set(ids) & set(original):
        raise ValueError('variant ID collision')
    write_rows(output/'inputs.jsonl', variants)
    write_rows(output/'manifest.jsonl', manifest)
    write_rows(output/'original_inputs.jsonl', [original[k] for k in edits])


def score(original_predictions, variant_predictions, gold, manifest_path):
    originals, variants, gold = map(read_rows, (original_predictions, variant_predictions, gold))
    manifest = [json.loads(x) for x in Path(manifest_path).read_text(encoding='utf-8').splitlines() if x.strip()]
    groups = {t: [] for t in ('claim_paraphrase','article_format')}
    seen = set()
    for row in manifest:
        key, vid, t = row['source_instance_id'], row['variant_instance_id'], row['transformation']
        if row.get('semantic_equivalence_checked') is not True or (key,t) in seen or t not in groups:
            raise ValueError('invalid or duplicate manifest entry')
        seen.add((key,t))
        a,b,g = originals[key],variants[vid],gold[key]
        groups[t].append({'instance_id':key,'variant_instance_id':vid,'verdict_same':a['verdict']==b['verdict'],'evidence_same':set(a['predicted_eids'])==set(b['predicted_eids']),'original_correct':a['verdict']==g['verdict'],'variant_correct':b['verdict']==g['verdict'],'original':a,'variant':b,'gold_verdict':g['verdict']})
    if len(groups['claim_paraphrase']) < 8 or {r['instance_id'] for r in groups['claim_paraphrase']} != {r['instance_id'] for r in groups['article_format']}:
        raise ValueError('need both variants for the same at least 8 claims')
    return {t:{'n':len(rows), **{k:{'count':sum(r[k] for r in rows),'fraction':sum(r[k] for r in rows)/len(rows)} for k in ('verdict_same','evidence_same','original_correct','variant_correct')},'cases':rows} for t,rows in groups.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--inputs',required=True); a.add_argument('--edits',required=True); a.add_argument('--output',type=Path,default=Path('data/robustness'))
    a=sub.add_parser('score'); a.add_argument('--original',required=True); a.add_argument('--variants',required=True); a.add_argument('--gold',required=True); a.add_argument('--manifest',required=True); a.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        if args.command=='prepare': prepare(args.inputs,args.edits,args.output)
        else:
            result=score(args.original,args.variants,args.gold,args.manifest); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('OK')
    except (ValueError, OSError, KeyError) as exc: p.exit(1,f'{exc}\n')

if __name__=='__main__': main()

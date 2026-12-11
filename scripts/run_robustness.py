"""Run only robustness variants, resuming valid results and stage checkpoints."""

import argparse
import json
import logging
import subprocess
import time
from datetime import datetime
from functools import partial
from pathlib import Path

from scripts.experiment import ExperimentClient, append_row, sha256, write_json
from scripts.io_helpers import input_index, read_rows
from src.agent import run_agent
from src.llm import LLMClient, LLMError, LLMResponseError
from src.self_check import self_check
from src.validation import validate_prediction


TRANSFORMATIONS = ('claim_paraphrase', 'article_format')


def validate_variants(originals, original_papers, variants, variant_papers, manifest):
    if len(manifest) != len(variants) or {r['variant_instance_id'] for r in manifest} != set(variants):
        raise ValueError('manifest does not match variant inputs')
    seen = set()
    for entry in manifest:
        key, kind = entry['source_instance_id'], entry['transformation']
        row = originals[key]
        variant = variants[entry['variant_instance_id']]
        if (key, kind) in seen or kind not in TRANSFORMATIONS:
            raise ValueError('duplicate or unknown transformation')
        seen.add((key, kind))
        human = entry['semantic_equivalence_checked'] is True and isinstance(entry['checked_by'], str)
        provisional = (entry['semantic_equivalence_checked'] is False and not entry['checked_by']
                       and entry.get('ai_equivalence_checked') is True and bool(entry.get('equivalence_note')))
        if not (human or provisional) or variant['instance_id'] != f'{key}__{kind}':
            raise ValueError(f'{key}: invalid variant provenance or ID')
        if kind == 'claim_paraphrase':
            text = variant['claim']['text']
            expected = {**row, 'instance_id': variant['instance_id'], 'claim': {**row['claim'], 'text': text}}
            if text == row['claim']['text'] or variant != expected:
                raise ValueError(f'{key}: paraphrase changes more than claim text')
        else:
            original = original_papers[row['article_path']]
            expected = {**original, 'blocks': [{**b, 'text': '\n' + b['text'] + '\n'} for b in original['blocks']]}
            if (variant != {**row, 'instance_id': variant['instance_id'], 'article_path': variant['article_path']}
                    or variant['article_path'] == row['article_path'] or variant_papers[variant['article_path']] != expected):
                raise ValueError(f'{key}: article formatting changes scientific content or block IDs')
    if len(seen) < 16 or any((key, kind) not in seen for key, _ in seen for kind in TRANSFORMATIONS):
        raise ValueError('need two transformations for each of at least eight claims')


def run(main_dir, input_dir, output_dir):
    original_config = main_dir / 'configuration.json'
    original = json.loads(original_config.read_bytes())
    path = Path(original['input'].replace('\\', '/'))
    source_rows, source_papers = input_index(path)
    variants, papers = input_index(input_dir / 'inputs.jsonl')
    manifest_path = input_dir / 'manifest.jsonl'
    manifest = [json.loads(line) for line in manifest_path.read_bytes().splitlines() if line.strip()]
    validate_variants(source_rows, source_papers, variants, papers, manifest)
    frozen = main_dir / 'agent_raw.jsonl'
    stored = read_rows(frozen)
    for entry in manifest:
        key = entry['source_instance_id']
        paper = source_papers[source_rows[key]['article_path']]
        validate_prediction(stored[key], key, {b['bid'] for b in paper['blocks']})
    if (sha256(path.read_bytes()) != original['inputs_sha256']
            or any(sha256(Path(p).read_bytes()) != digest for p, digest in original['papers_sha256'].items())
            or any(sha256(Path(p).read_bytes()) != digest for p, digest in original['code_sha256'].items())):
        raise ValueError('main experiment inputs, papers or executing code differ from the frozen version')
    client = LLMClient.from_env()
    settings = {'model': client.model, 'endpoint': client.endpoint, 'generation': client.generation,
                'timeout_seconds': client.timeout, 'retries': client.retries, 'max_prompt_bytes': client.max_prompt_bytes}
    if any(value != original[key] for key, value in settings.items()):
        raise ValueError('API settings differ from the main run')
    output_dir.mkdir(parents=True, exist_ok=True)
    interval = original['min_interval_seconds']
    expected = {**settings, 'code_sha256': original['code_sha256'], 'retrieval_top_k': original['retrieval_top_k'],
                'min_interval_seconds': interval, 'main_configuration_sha256': sha256(original_config.read_bytes()),
                'main_agent_predictions_sha256': sha256(frozen.read_bytes()), 'manifest_sha256': sha256(manifest_path.read_bytes()),
                'inputs_sha256': sha256((input_dir / 'inputs.jsonl').read_bytes()),
                'papers_sha256': {p: sha256(Path(p).read_bytes()) for p in papers}}
    config = output_dir / 'configuration.json'
    if config.exists():
        previous = json.loads(config.read_bytes())
        if expected != {k: previous[k] for k in expected}:
            raise ValueError('robustness inputs or configuration changed; use a new run directory')
    else:
        write_json(config, {**expected, 'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                            'created_at': datetime.now().astimezone().isoformat()})
    log = output_dir / 'pipeline.log'
    logging.basicConfig(filename=log, encoding='utf-8', level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s %(message)s')
    checkpoints = output_dir / 'stages'
    checkpoints.mkdir(exist_ok=True)
    tracked = ExperimentClient(client, checkpoints, interval)
    dest = output_dir / 'agent_raw.jsonl'
    completed = read_rows(dest) if dest.exists() and dest.stat().st_size else {}
    for key, prediction in completed.items():
        validate_prediction(prediction, key, {b['bid'] for b in papers[variants[key]['article_path']]['blocks']})

    failed = False
    for key, variant in variants.items():
        if key in completed:
            continue
        started = time.monotonic()
        event = {'instance_id': key, 'method': 'agent'}
        try:
            prediction = run_agent(variant, client=tracked, self_check=partial(self_check, client=tracked))
            append_row(dest, prediction)
            completed[key] = prediction
            event.update(status='ok')
            print(f"{key}: {prediction['verdict']}", flush=True)
        except (LLMError, ValueError) as exc:
            failed = True
            event.update(status='error', error=str(exc))
            print(f'{key}: {exc}', flush=True)
            if isinstance(exc, LLMError) and not isinstance(exc, LLMResponseError):
                return 1
        finally:
            append_row(output_dir / 'claims.jsonl', {**event, 'elapsed_s': time.monotonic() - started})
    print(f'Completed {len(completed)}/{len(variants)} robustness variants.', flush=True)
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-run', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, default=Path('data/robustness'))
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.main_run, args.inputs, args.run_dir))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'{exc}\n')

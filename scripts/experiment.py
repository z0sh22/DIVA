"""Run the DIVA pilot or a resumable experiment from the repository root."""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from run import read_inputs
from scripts.io_helpers import read_rows
from src.agent import run_agent
from src.baseline import DEFAULT_CONTEXT_BYTES, predict
from src.llm import LLMClient, LLMError, LLMResponseError, encode_json
from src.paper_loader import load_paper
from src.self_check import self_check
from src.validation import prediction_from_model, validate_prediction


FILENAMES = {'baseline': 'llm_raw.jsonl', 'agent': 'agent_raw.jsonl'}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def append_row(path, row):
    with path.open('a', encoding='utf-8', newline='\n') as file:
        file.write(encode_json(row) + '\n')
        file.flush()
        os.fsync(file.fileno())


def write_json(path, record):
    with NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, dir=path.parent) as file:
        temporary = Path(file.name)
        try:
            file.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ExperimentClient:
    def __init__(self, client, directory, interval):
        self.client = client
        self.directory = directory
        self.interval = interval
        self.last_request = None

    def complete(self, system_prompt, payload, *, instance_id, stage):
        digest = sha256(encode_json([instance_id, stage, system_prompt, payload]).encode('utf-8'))
        checkpoint = self.directory / f'{stage}-{digest}.json'
        if checkpoint.is_file():
            return json.loads(checkpoint.read_text(encoding='utf-8'))['response']
        if self.last_request is not None:
            time.sleep(max(0, self.interval - (time.monotonic() - self.last_request)))
        started = self.last_request = time.monotonic()
        entry = {'instance_id': instance_id, 'stage': stage, 'prompt_sha256': digest,
                 'started_at': datetime.now().astimezone().isoformat()}
        try:
            response = self.client.complete(system_prompt, payload, instance_id=instance_id, stage=stage)
            blocks = payload['evidence'] if stage == 'verification' else payload['article']['blocks']
            try:
                prediction_from_model(response, instance_id, blocks)
            except ValueError as exc:
                raise LLMResponseError(f'{stage}: response failed prediction validation') from exc
            entry.update(status='ok', **self.client.last_call, elapsed_s=time.monotonic() - started)
            write_json(checkpoint, {**entry, 'response': response})
        except LLMError as exc:
            entry.update(status='error', error=str(exc), **self.client.last_call,
                         elapsed_s=time.monotonic() - started)
            append_row(self.directory.parent / 'calls.jsonl', entry)
            raise
        append_row(self.directory.parent / 'calls.jsonl', entry)
        return response


def configure(input_path, records, destination, client, budget, interval):
    paths = sorted({row['article_path'] for row in records})
    code = ('src/retrieval.py', 'src/baseline.py', 'src/agent.py', 'src/self_check.py',
            'src/llm.py', 'src/prompts.py', 'scripts/experiment.py')
    config = {
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'model': client.model, 'provider': urlsplit(client.endpoint).hostname,
        'endpoint': client.endpoint, 'generation': client.generation, 'timeout_seconds': client.timeout,
        'retries': client.retries, 'min_interval_seconds': interval, 'retrieval_top_k': 5,
        'baseline_context_bytes': budget, 'max_prompt_bytes': client.max_prompt_bytes,
        'input': str(input_path), 'inputs_sha256': sha256(input_path.read_bytes()),
        'papers_sha256': {path: sha256(Path(path).read_bytes()) for path in paths},
        'code_sha256': {path: sha256(Path(path).read_bytes()) for path in code},
    }
    path = destination / 'configuration.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        previous.pop('created_at')
        if config != previous:
            raise ValueError(f'{path}: model, data or run configuration changed; use a new directory')
    else:
        write_json(path, {**config, 'created_at': datetime.now().astimezone().isoformat()})


def execute(args):
    records = read_inputs(args.input)
    by_id = {row['instance_id']: row for row in records}
    papers = {path: load_paper(path) for path in {row['article_path'] for row in records}}
    for row in records:
        if row['paper_id'] != papers[row['article_path']]['paper_id']:
            raise ValueError(f"{row['instance_id']}: mismatched paper_id")
    selected = records if args.all else [by_id[args.claim]]
    client = LLMClient.from_env()
    budget = int(os.getenv('SCIAUDIT_CONTEXT_BYTES', str(DEFAULT_CONTEXT_BYTES)))
    if budget < 1:
        raise ValueError('SCIAUDIT_CONTEXT_BYTES must be positive')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    configure(args.input, records, args.run_dir, client, budget, args.interval)
    checkpoints = args.run_dir / 'stages'
    checkpoints.mkdir(exist_ok=True)
    tracked = ExperimentClient(client, checkpoints, args.interval)
    logging.basicConfig(filename=args.run_dir / 'pipeline.log', encoding='utf-8', level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s %(message)s')

    completed = {}
    for method, name in FILENAMES.items():
        path = args.run_dir / name
        completed[method] = read_rows(path) if path.exists() and path.stat().st_size else {}
        for key, prediction in completed[method].items():
            paper = papers[by_id[key]['article_path']]
            validate_prediction(prediction, key, {block['bid'] for block in paper['blocks']})

    failures = 0
    for row in selected:
        key = row['instance_id']
        for method in FILENAMES:
            if key in completed[method]:
                continue
            started = time.monotonic()
            try:
                if method == 'baseline':
                    prediction = predict(row, client=tracked, max_context_bytes=budget)
                else:
                    prediction = run_agent(row, client=tracked,
                                           self_check=lambda iid, verification, paper:
                                           self_check(iid, verification, paper, client=tracked))
                append_row(args.run_dir / FILENAMES[method], prediction)
                completed[method][key] = prediction
            except (LLMError, ValueError) as exc:
                failures += 1
                append_row(args.run_dir / 'claims.jsonl', {'instance_id': key, 'method': method,
                           'status': 'error', 'error': str(exc), 'elapsed_s': time.monotonic() - started})
                print(f'{key} {method}: {exc}', flush=True)
                if not args.all or isinstance(exc, LLMError) and not isinstance(exc, LLMResponseError):
                    return 1
                continue
            append_row(args.run_dir / 'claims.jsonl', {'instance_id': key, 'method': method,
                       'status': 'ok', 'elapsed_s': time.monotonic() - started})
            print(f"{key} {method}: {prediction['verdict']}", flush=True)
    print('Completed: ' + ', '.join(f'{name}={len(rows)}' for name, rows in completed.items()))
    return int(bool(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/submission/inputs.jsonl'))
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--interval', type=float, default=7, help='Minimum seconds between calls')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--claim')
    selection.add_argument('--all', action='store_true')
    args = parser.parse_args()
    try:
        if not 0 <= args.interval < float('inf'):
            raise ValueError('--interval must be finite and nonnegative')
        raise SystemExit(execute(args))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')

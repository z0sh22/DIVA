"""Run SciAudit methods on a claim-input JSONL file."""

import argparse
import json
import logging
import os
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.agent import run_agent
from src.baseline import DEFAULT_CONTEXT_BYTES, predict
from src.llm import LLMClient, LLMError, encode_json
from src.validation import validate_input


def read_inputs(path):
    records = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_num, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                validate_input(record)
                instance_id = record["instance_id"]
                if instance_id in seen:
                    raise ValueError(f"duplicate instance_id: {instance_id}")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
            records.append(record)
            seen.add(instance_id)
    if not records:
        raise ValueError(f"{path}: no claims found")
    return records


def write_predictions(records, output_path, predict_one):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp") as target:
            temporary_path = Path(target.name)
            for record in records:
                try:
                    target.write(encode_json(predict_one(record)) + "\n")
                except (LLMError, OSError, ValueError) as exc:
                    raise RuntimeError(f"{record['instance_id']}: {exc}") from exc
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _agent_self_check():
    try:
        from src.self_check import self_check
    except ModuleNotFoundError as exc:
        if exc.name != "src.self_check":
            raise
        raise ValueError("agent requires src.self_check.self_check; Verification can run independently") from None
    return self_check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=Path("logs/run.log"))
    args = parser.parse_args(argv)
    try:
        paths = {path.resolve() for path in (args.input, args.output, args.log)}
        if len(paths) != 3:
            raise ValueError("input, output, and log must be distinct paths")
        self_check = _agent_self_check() if args.method == "agent" else None
        records = read_inputs(args.input)
        client = LLMClient.from_env()
        if args.method == "baseline":
            budget = int(os.getenv("SCIAUDIT_CONTEXT_BYTES", str(DEFAULT_CONTEXT_BYTES)))
            if budget < 1:
                raise ValueError("SCIAUDIT_CONTEXT_BYTES must be positive")
            predict_one = partial(predict, client=client, max_context_bytes=budget)
        else:
            predict_one = partial(run_agent, self_check=partial(self_check, client=client), client=client)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=args.log, encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s %(message)s")
        write_predictions(records, args.output, predict_one)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

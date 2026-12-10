"""Make one REAL API call to verify model credentials and JSON-mode compatibility.

No article or claim data are sent. The output is a synthetic connectivity check only.
"""
import argparse
import logging
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm import LLMClient, LLMError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--yes', action='store_true', help='Confirm the request may consume API quota')
    args = p.parse_args()
    if not args.yes:
        p.error('pass --yes to make one real API request')
    try:
        client = LLMClient.from_env(retries=0)
        logging.basicConfig(level=logging.INFO, format='%(message)s')
        print(f'Connecting to {client.endpoint} with model {client.model} (key hidden)')
        answer = client.complete('Return a JSON object with the string key "status" equal to "ok".',
                                 {'test': 'connectivity only'}, instance_id='synthetic_smoke', stage='connectivity')
        if answer.get('status') != 'ok':
            raise ValueError('expected status=ok in the JSON response')
        print('OK: API accepted request, returned valid JSON, and provided expected content')
    except (LLMError, OSError, ValueError) as exc:
        p.exit(1, f'API smoke test failed: {exc}\n')


if __name__ == '__main__':
    main()

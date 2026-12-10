import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import run
from scripts import api_smoke
from src.llm import LLMClient, LLMError
from src.prompts import BASELINE_PROMPT, SELF_CHECK_PROMPT, VERIFICATION_PROMPT


BASE_URL = 'https://generativelanguage.googleapis.com/v1beta/openai'
ENDPOINT = BASE_URL + '/chat/completions'
TEST_KEY = 'synthetic-key-for-tests'


def provider_response(content):
    body = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(content)}}]}
    return BytesIO(json.dumps(body).encode())


class GeminiTests(unittest.TestCase):
    def test_both_cli_methods_load_dotenv_and_use_expected_payloads(self):
        calls = []

        def fake_transport(request, *, timeout):
            self.assertEqual(request.full_url, ENDPOINT)
            self.assertEqual(request.get_header('Authorization'), f'Bearer {TEST_KEY}')
            self.assertEqual(timeout, 120)
            body = json.loads(request.data)
            self.assertEqual(body['response_format'], {'type': 'json_object'})
            self.assertEqual(body['model'], 'gemini-2.5-flash')
            system, user = body['messages']
            contents = json.loads(user['content'])
            calls.append(system['content'])
            if system['content'] == BASELINE_PROMPT:
                self.assertTrue(contents['article_complete'])
                self.assertIn('blocks', contents['article'])
            elif system['content'] == VERIFICATION_PROMPT:
                self.assertIn('b003', [block['bid'] for block in contents['evidence']])
                self.assertNotIn('article', contents)
            else:
                self.assertEqual(system['content'], SELF_CHECK_PROMPT)
                self.assertEqual(contents['previous_prediction']['predicted_eids'], ['b003'])
                self.assertIn('blocks', contents['article'])
            return provider_response({'verdict': 'warranted', 'confidence': .8, 'predicted_eids': ['b003'],
                                      'issue_tags': [], 'rationale_short': 'Table b003 reports the accuracy.'})

        with TemporaryDirectory() as directory:
            root = Path(directory)
            env_path = root / '.env'
            env_path.write_text(f'SCIAUDIT_API_KEY={TEST_KEY}\nSCIAUDIT_BASE_URL={BASE_URL}\n'
                                'SCIAUDIT_MODEL=gemini-2.5-flash\nSCIAUDIT_TIMEOUT=60\n', encoding='utf-8-sig')
            with (patch.dict(os.environ, {'SCIAUDIT_TIMEOUT': '120'}, clear=True),
                  patch('src.llm._ENV_FILE', env_path), patch('run.logging.basicConfig'),
                  patch('src.llm.urlopen', side_effect=fake_transport)):
                for method in ('baseline', 'agent'):
                    path = root / f'{method}.jsonl'
                    run.main(['--method', method, '--input', 'data/examples/inputs.jsonl', '--output', str(path)])
                    self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['instance_id'], 'demo_01')
        self.assertEqual(calls, [BASELINE_PROMPT, VERIFICATION_PROMPT, SELF_CHECK_PROMPT])

    def test_nonretryable_gemini_errors_report_status_without_response_body(self):
        for status, name in ((400, 'INVALID_ARGUMENT'), (401, 'UNAUTHENTICATED'),
                             (403, 'PERMISSION_DENIED'), (404, 'NOT_FOUND')):
            body = {'error': {'status': name, 'message': f'sensitive details {TEST_KEY}'}}
            error = HTTPError(ENDPOINT, status, 'error', None, BytesIO(json.dumps(body).encode()))
            with self.subTest(status=status), patch('src.llm.urlopen', side_effect=error) as transport:
                client = LLMClient(BASE_URL, TEST_KEY, 'gemini-2.5-flash')
                with self.assertRaisesRegex(LLMError, f'HTTP {status}.*{name}') as failure:
                    client.complete('Return JSON', {}, instance_id='demo', stage='verification')
                self.assertNotIn(TEST_KEY, str(failure.exception))
                transport.assert_called_once()

    def test_smoke_uses_dotenv_and_never_retries_rate_limit(self):
        with TemporaryDirectory() as directory:
            env = Path(directory) / '.env'
            env.write_text(f'SCIAUDIT_API_KEY={TEST_KEY}\nSCIAUDIT_BASE_URL={BASE_URL}\n'
                           'SCIAUDIT_MODEL=gemini-2.5-flash\nSCIAUDIT_RETRIES=3\n', encoding='utf-8')
            error = HTTPError(ENDPOINT, 429, 'rate limit', None, BytesIO(b''))
            with (patch.dict(os.environ, {}, clear=True), patch('src.llm._ENV_FILE', env),
                  patch.object(sys, 'argv', ['api_smoke.py', '--yes']),
                  patch('src.llm.urlopen', side_effect=error) as transport,
                  redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr):
                with self.assertRaises(SystemExit) as failure:
                    api_smoke.main()
                self.assertEqual(failure.exception.code, 1)
                self.assertIn('HTTP 429', stderr.getvalue())
                transport.assert_called_once()
                self.assertEqual(transport.call_args.args[0].full_url, ENDPOINT)

    def test_oversized_context_fails_before_network(self):
        client = LLMClient(BASE_URL, TEST_KEY, 'gemini-2.5-flash', max_prompt_bytes=64)
        with patch('src.llm.urlopen') as transport:
            with self.assertRaisesRegex(LLMError, 'self_check: prompt is .* above the configured limit'):
                client.complete('Return JSON', {'text': 'é' * 40}, instance_id='demo', stage='self_check')
            transport.assert_not_called()

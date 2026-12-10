"""Configurable client for an OpenAI-compatible Chat Completions endpoint."""

import http.client
import json
import logging
import math
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv

logger = logging.getLogger(__name__)
_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
_GEMINI_HOST = "generativelanguage.googleapis.com"
_GEMINI_PROMPT_BYTES = 512 * 1024
_GOOGLE_STATUS = {"INVALID_ARGUMENT", "FAILED_PRECONDITION", "UNAUTHENTICATED", "PERMISSION_DENIED",
                  "NOT_FOUND", "RESOURCE_EXHAUSTED", "UNAVAILABLE"}


class LLMError(RuntimeError):
    """Technical failure during a model call."""


class LLMResponseError(LLMError):
    """The provider returned an unusable response."""


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _google_error_details(error):
    try:
        details = json.loads(error.read(16_384))["error"]
        status = details.get("status")
        message = details.get("message", "")
    except (AttributeError, KeyError, TypeError, ValueError, OSError, http.client.HTTPException):
        return ""
    if isinstance(message, str) and "user location is not supported" in message.lower():
        return " (Gemini API is unavailable from the request location)"
    return f" ({status})" if isinstance(status, str) and status in _GOOGLE_STATUS else ""


class LLMClient:
    def __init__(self, base_url, api_key, model, *, timeout=60, retries=2, generation=None, rates=None,
                 max_prompt_bytes=None):
        url = urlsplit(base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment):
            raise ValueError("SCIAUDIT_BASE_URL must be an HTTP(S) API base URL without credentials or a query")
        if not math.isfinite(timeout) or timeout <= 0 or not 0 <= retries <= 10:
            raise ValueError("LLM timeout must be positive and retries must be between 0 and 10")
        if max_prompt_bytes is not None and max_prompt_bytes < 1:
            raise ValueError("SCIAUDIT_MAX_PROMPT_BYTES must be positive")
        self.is_gemini = url.hostname == _GEMINI_HOST
        if self.is_gemini and max_prompt_bytes is None:
            max_prompt_bytes = _GEMINI_PROMPT_BYTES
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.generation = generation or {}
        self.rates = rates
        self.max_prompt_bytes = max_prompt_bytes
        self.last_call = {}

    @classmethod
    def from_env(cls, *, retries=None):
        load_dotenv(_ENV_FILE, encoding="utf-8-sig", override=False)
        model = os.getenv("SCIAUDIT_MODEL", "").strip()
        key = (os.getenv("SCIAUDIT_API_KEY") or os.getenv("OPENAI_API_KEY", "")).strip()
        if not model or not key:
            raise ValueError("set SCIAUDIT_MODEL and SCIAUDIT_API_KEY (or OPENAI_API_KEY)")
        base_url = os.getenv("SCIAUDIT_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        generation = {}
        temperature = os.getenv("SCIAUDIT_TEMPERATURE")
        if temperature is not None:
            generation["temperature"] = float(temperature)
            if not 0 <= generation["temperature"] <= 2:
                raise ValueError("SCIAUDIT_TEMPERATURE must be between 0 and 2")
        max_tokens = os.getenv("SCIAUDIT_MAX_COMPLETION_TOKENS")
        if max_tokens is not None:
            generation["max_completion_tokens"] = int(max_tokens)
            if generation["max_completion_tokens"] < 1:
                raise ValueError("SCIAUDIT_MAX_COMPLETION_TOKENS must be positive")
        rate_settings = (os.getenv("SCIAUDIT_INPUT_USD_PER_MILLION"), os.getenv("SCIAUDIT_OUTPUT_USD_PER_MILLION"))
        rates = None
        if any(rate is not None for rate in rate_settings):
            if any(rate is None for rate in rate_settings):
                raise ValueError("set both token prices to estimate cost")
            rates = tuple(float(rate) for rate in rate_settings)
            if not all(math.isfinite(rate) and rate >= 0 for rate in rates):
                raise ValueError("token prices must be finite and non-negative")
        max_bytes = os.getenv("SCIAUDIT_MAX_PROMPT_BYTES")
        return cls(base_url, key, model, timeout=float(os.getenv("SCIAUDIT_TIMEOUT", "60")),
                   retries=int(os.getenv("SCIAUDIT_RETRIES", "2")) if retries is None else retries,
                   generation=generation, rates=rates, max_prompt_bytes=int(max_bytes) if max_bytes else None)

    def complete(self, system_prompt, payload, *, instance_id, stage):
        self.last_call = {"attempts": 0, "usage": None, "reported_model": None}
        response_format = {"type": "json_object"}
        user_content = encode_json(payload)
        prompt_bytes = len(system_prompt.encode("utf-8")) + len(user_content.encode("utf-8"))
        if self.max_prompt_bytes is not None and prompt_bytes > self.max_prompt_bytes:
            raise LLMError(f"{stage}: prompt is {prompt_bytes} UTF-8 bytes, above the configured limit "
                           f"of {self.max_prompt_bytes}; no request sent")
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": response_format,
            **self.generation,
        }
        request = Request(self.endpoint, data=encode_json(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        for attempt in range(1, self.retries + 2):
            self.last_call["attempts"] = attempt
            logger.info("llm_request instance_id=%r stage=%s model=%s attempt=%s prompt_bytes=%s params=%s",
                        instance_id, stage, self.model, attempt, prompt_bytes,
                        {"response_format": response_format, "timeout": self.timeout, **self.generation})
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
            except HTTPError as exc:
                reason = f"HTTP {exc.code}"
                retryable = exc.code in {408, 429} or 500 <= exc.code < 600
                if self.is_gemini and (not retryable or attempt > self.retries):
                    reason += _google_error_details(exc)
                exc.close()
                if not retryable:
                    raise LLMError(f"{stage}: provider returned {reason}") from None
            except URLError as exc:
                reason = f"connection error ({type(exc.reason).__name__})"
            except (OSError, http.client.HTTPException) as exc:
                reason = type(exc).__name__
            else:
                return self._parse(raw, instance_id=instance_id, stage=stage, attempt=attempt)
            if attempt > self.retries:
                raise LLMError(f"{stage}: request failed after {attempt} attempt(s): {reason}")
            logger.warning("llm_retry instance_id=%r stage=%s attempt=%s reason=%s", instance_id, stage, attempt, reason)
            time.sleep(min(2 ** (attempt - 1), 8))

    def _parse(self, raw, *, instance_id, stage, attempt):
        try:
            result = json.loads(raw)
            if isinstance(result, dict):
                usage = result.get("usage")
                self.last_call["usage"] = {
                    name: usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if type(usage.get(name)) is int
                } if isinstance(usage, dict) else None
                model = result.get("model")
                if isinstance(model, str) and model.startswith(self.model.split('-', 1)[0] + '-'):
                    self.last_call["reported_model"] = model
            choice = result["choices"][0]
            if choice.get("finish_reason") not in {None, "stop"}:
                raise ValueError("generation did not finish normally")
            content = choice["message"]["content"]
            prediction = json.loads(content, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
            if not isinstance(prediction, dict):
                raise ValueError("model content is not a JSON object")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise LLMResponseError(f"{stage}: provider returned incomplete or invalid JSON output") from None

        usage = result.get("usage")
        cost = None
        if self.rates is not None and isinstance(usage, dict):
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            if all(type(count) is int and count >= 0 for count in counts):
                cost = sum(count * rate for count, rate in zip(counts, self.rates)) / 1_000_000
        logger.info("llm_response instance_id=%r stage=%s model=%s calls=%s usage=%s estimated_usd=%s",
                    instance_id, stage, result.get("model", self.model), attempt, usage, cost)
        return prediction

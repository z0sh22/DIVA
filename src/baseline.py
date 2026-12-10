"""One-pass claim annotation with the full article as model context."""

import logging
from collections import deque

from .llm import LLMClient, LLMResponseError, encode_json
from .paper_loader import load_paper
from .prompts import BASELINE_PROMPT
from .validation import prediction_from_model, validate_input


DEFAULT_CONTEXT_BYTES = 48_000
logger = logging.getLogger(__name__)


def _spread_indices(size):
    intervals = deque([(0, size)])
    while intervals:
        lo, hi = intervals.popleft()
        if lo < hi:
            mid = (lo + hi) // 2
            yield mid
            intervals.extend(((lo, mid), (mid + 1, hi)))


def _build_context(claim, paper, budget):
    blocks = paper["blocks"]
    payload = {"claim": claim, "article_complete": True, "article": {**paper, "blocks": []}}
    base_size = len(encode_json(payload).encode("utf-8"))
    block_sizes = [len(encode_json(block).encode("utf-8")) for block in blocks]
    if base_size + sum(block_sizes) + len(blocks) - 1 <= budget:
        payload["article"]["blocks"] = blocks
        return payload

    payload["article_complete"] = False
    remaining = budget - len(encode_json(payload).encode("utf-8"))
    selected = []
    for index in _spread_indices(len(blocks)):
        size = block_sizes[index] + bool(selected)  # comma between blocks
        if size <= remaining:
            selected.append(index)
            remaining -= size
    if not selected:
        raise ValueError("baseline context budget is too small to fit the claim and one complete article block")
    payload["article"]["blocks"] = [blocks[index] for index in sorted(selected)]
    return payload


def predict(record, *, client=None, max_context_bytes=DEFAULT_CONTEXT_BYTES):
    """Use a single LLM inference to locate evidence and judge a claim."""
    validate_input(record)
    paper = load_paper(record["article_path"])
    if record["paper_id"] != paper["paper_id"]:
        raise ValueError("input paper_id differs from the article paper_id")

    context = _build_context(record["claim"]["text"], paper, max_context_bytes)
    blocks = context["article"]["blocks"]
    instance_id = record["instance_id"]
    total_chars = sum(len(block["text"]) for block in paper["blocks"])
    selected_chars = sum(len(block["text"]) for block in blocks)
    logger.info("baseline_context instance_id=%r bids=%s block_fraction=%.4f text_fraction=%.4f budget_bytes=%s",
                instance_id, [block["bid"] for block in blocks], len(blocks) / len(paper["blocks"]),
                selected_chars / total_chars, max_context_bytes)
    client = LLMClient.from_env() if client is None else client
    response = client.complete(BASELINE_PROMPT, context, instance_id=instance_id, stage="baseline")
    try:
        return prediction_from_model(response, instance_id, blocks)
    except ValueError as exc:
        raise LLMResponseError(f"baseline: {exc}") from exc

"""SciAudit agent orchestration and its independent Verification stage."""

import logging

from .llm import LLMClient, LLMResponseError
from .paper_loader import load_paper
from .prompts import VERIFICATION_PROMPT
from .retrieval import retrieve
from .validation import prediction_from_model, require_text, validate_input, validate_prediction


logger = logging.getLogger(__name__)


def _evidence_by_id(evidence):
    if not isinstance(evidence, list):
        raise ValueError("evidence must be a list of blocks")
    by_id = {}
    for block in evidence:
        if not isinstance(block, dict):
            raise ValueError("an evidence block must be an object")
        bid = block.get("bid")
        require_text(bid, "evidence.bid")
        require_text(block.get("text"), "evidence.text")
        if bid in by_id:
            raise ValueError(f"duplicate evidence bid: {bid}")
        page = block.get("page")
        page_number = type(page) is int or (type(page) is float and page.is_integer())
        page_label = isinstance(page, str) and bool(page)
        if page is not None and not (page_label or (page_number and page >= 1)):
            raise ValueError(f"evidence.page for {bid} must be a page label or positive integer")
        by_id[bid] = {"bid": bid, "text": block["text"], "page": page}
    return by_id


def verify(instance_id, claim, evidence, *, article_metadata=None, client=None):
    """Judge a claim against retrieved evidence and return its cited blocks."""
    require_text(instance_id, "instance_id")
    require_text(claim, "claim")
    by_id = _evidence_by_id(evidence)
    if not by_id:
        return {
            "claim": claim,
            "evidence": [],
            "verdict": "insufficient",
            "rationale": "Retrieval returned no evidence to verify this claim.",
            "confidence": 0.0,
            "issue_tags": ["evidence_missing_or_incomplete"],
        }

    payload = {"claim": claim, "evidence": list(by_id.values())}
    if article_metadata is not None:
        if not isinstance(article_metadata, dict):
            raise ValueError("article_metadata must be an object")
        payload["article_metadata"] = {
            key: article_metadata[key] for key in ("paper_id", "title") if key in article_metadata
        }
        for key, value in payload["article_metadata"].items():
            require_text(value, key)
    client = LLMClient.from_env() if client is None else client
    response = client.complete(VERIFICATION_PROMPT, payload, instance_id=instance_id, stage="verification")
    try:
        prediction = prediction_from_model(response, instance_id, by_id.values())
    except ValueError as exc:
        raise LLMResponseError(f"verification: {exc}") from exc
    return {
        "claim": claim,
        "evidence": [by_id[bid] for bid in prediction["predicted_eids"]],
        "verdict": prediction["verdict"],
        "rationale": prediction["rationale_short"],
        "confidence": prediction["confidence"],
        "issue_tags": prediction["issue_tags"],
    }


def run_agent(record, *, self_check, client=None):
    """Pass Retrieval and Verification results to the team's Self-check stage."""
    validate_input(record)
    paper = load_paper(record["article_path"])
    if record["paper_id"] != paper["paper_id"]:
        raise ValueError("input paper_id differs from the article paper_id")
    instance_id = record["instance_id"]
    retrieved = retrieve(record["claim"]["text"], paper["blocks"])
    logger.info("retrieval instance_id=%r bids=%s", instance_id, [b["bid"] for b in retrieved["evidence"]])
    verification = verify(instance_id, **retrieved, article_metadata=paper, client=client)
    logger.info("verification instance_id=%r verdict=%s bids=%s confidence=%s issue_tags=%s rationale=%r",
                instance_id, verification["verdict"], [b["bid"] for b in verification["evidence"]],
                verification["confidence"], verification["issue_tags"], verification["rationale"])
    prediction = self_check(instance_id, verification, paper)
    validate_prediction(prediction, instance_id, {block["bid"] for block in paper["blocks"]})
    logger.info("self_check instance_id=%r verdict=%s bids=%s", instance_id,
                prediction["verdict"], prediction["predicted_eids"])
    return prediction

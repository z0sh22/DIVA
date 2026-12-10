"""Validate claim inputs and predictions against the project schemas."""

import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError


_SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
_INPUT = Draft202012Validator(json.loads((_SCHEMAS / "claim_input.schema.json").read_text(encoding="utf-8")))
_PREDICTION = Draft202012Validator(json.loads((_SCHEMAS / "prediction.schema.json").read_text(encoding="utf-8")))
ISSUE_TAGS = tuple(_PREDICTION.schema["properties"]["issue_tags"]["items"]["enum"])


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _validate(validator, value):
    try:
        validator.validate(value)
    except ValidationError as exc:
        location = ".".join(map(str, exc.absolute_path)) or "record"
        raise ValueError(f"{location}: {exc.message}") from exc


def validate_input(record):
    _validate(_INPUT, record)
    for field in ("instance_id", "paper_id", "article_path"):
        require_text(record[field], field)
    require_text(record["claim"]["text"], "claim.text")


def validate_prediction(prediction, instance_id, allowed_bids):
    _validate(_PREDICTION, prediction)
    if prediction["instance_id"] != instance_id:
        raise ValueError("prediction instance_id differs from the original instance_id")
    if not math.isfinite(prediction["confidence"]):
        raise ValueError("confidence must be finite")
    require_text(prediction["rationale_short"], "rationale_short")
    missing = set(prediction["predicted_eids"]) - allowed_bids
    if missing:
        raise ValueError(f"predicted_eids contains unavailable bid(s): {', '.join(sorted(missing))}")
    if prediction["verdict"] != "insufficient" and not prediction["predicted_eids"]:
        raise ValueError("the selected verdict requires at least one evidence block")


def prediction_from_model(response, instance_id, blocks):
    if not isinstance(response, dict) or "instance_id" in response:
        raise ValueError("expected a JSON prediction object without instance_id")
    prediction = {"instance_id": instance_id, **response}
    validate_prediction(prediction, instance_id, {block["bid"] for block in blocks})
    return prediction

_ANNOTATION = Draft202012Validator(json.loads((_SCHEMAS / 'student_annotation.schema.json').read_text(encoding='utf-8')))
_REVIEW = Draft202012Validator(json.loads((_SCHEMAS / 'review.schema.json').read_text(encoding='utf-8')))


def validate_annotation(record, instance_id, allowed_bids):
    _validate(_ANNOTATION, record)
    if record['instance_id'] != instance_id:
        raise ValueError('annotation instance_id mismatch')
    if not math.isfinite(record['human_minutes']):
        raise ValueError('human_minutes must be finite')
    require_text(record['rationale'], 'rationale')
    if set(record['supporting_eids']) - allowed_bids:
        raise ValueError('unknown supporting_eids')
    if record['verdict'] != 'insufficient' and not record['supporting_eids']:
        raise ValueError('verdict requires evidence')
    if record['method'] == 'final' and (not record['reviewer_id'] or record['reviewer_id'] == record['annotator_id'] or record['review_status'] not in {'agreed', 'resolved'}):
        raise ValueError('final annotation requires an independent reviewer and resolved status')


def validate_review(record, instance_id, allowed_bids):
    _validate(_REVIEW, record)
    if record['instance_id'] != instance_id or record['author_id'] == record['reviewer_id']:
        raise ValueError('review must match instance and use independent reviewer')
    if set(record.get('suggested_eids', [])) - allowed_bids:
        raise ValueError('unknown suggested_eids')

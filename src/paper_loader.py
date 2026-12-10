"""Read and validate a full SciAudit paper."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError


_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "paper.schema.json"
_VALIDATOR = Draft202012Validator(json.loads(_SCHEMA_PATH.read_text(encoding="utf-8")))


def validate_paper(paper):
    try:
        _VALIDATOR.validate(paper)
    except ValidationError as exc:
        location = ".".join(map(str, exc.absolute_path)) or "paper"
        raise ValueError(f"{location}: {exc.message}") from exc

    seen = set()
    for block in paper["blocks"]:
        bid = block["bid"]
        if bid in seen:
            raise ValueError(f"duplicate block ID: {bid}")
        seen.add(bid)


def load_paper(article_path):
    path = Path(article_path)
    try:
        paper = json.loads(path.read_text(encoding="utf-8-sig"))
        validate_paper(paper)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return paper

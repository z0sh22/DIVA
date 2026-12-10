"""Independent scientific re-check using the team's shared LLM client."""
import logging
from .llm import LLMClient, LLMResponseError
from .prompts import SELF_CHECK_PROMPT
from .validation import prediction_from_model, require_text
from .paper_loader import validate_paper

logger = logging.getLogger(__name__)


def self_check(instance_id, verification, paper, *, client=None):
    validate_paper(paper)
    require_text(instance_id, 'instance_id')
    require_text(verification['claim'], 'claim')
    by_id = {b['bid']: b for b in paper['blocks']}
    cited = verification['evidence']
    ids = [b['bid'] for b in cited]
    problems = [bid for bid in ids if bid not in by_id]
    mismatches = [b['bid'] for b in cited if b['bid'] in by_id and
                  (b['text'] != by_id[b['bid']]['text'] or b.get('page') != by_id[b['bid']].get('page'))]
    previous = {k: verification[k] for k in ('verdict', 'rationale', 'confidence', 'issue_tags')}
    previous['predicted_eids'] = ids
    payload = {'claim': verification['claim'], 'article': paper,
               'previous_prediction': previous, 'unknown_bids': problems,
               'mismatched_blocks': mismatches}
    client = LLMClient.from_env() if client is None else client
    response = client.complete(SELF_CHECK_PROMPT, payload, instance_id=instance_id, stage='self_check')
    try:
        result = prediction_from_model(response, instance_id, paper['blocks'])
    except ValueError as exc:
        raise LLMResponseError(f'self_check: {exc}') from exc
    logger.info('self_check_detail instance_id=%r previous=%r unknown=%r mismatched=%r final=%r verdict_changed=%s evidence_changed=%s',
                instance_id, previous, problems, mismatches, result,
                previous['verdict'] != result['verdict'], set(ids) != set(result['predicted_eids']))
    return result

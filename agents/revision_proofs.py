"""Reuse one review's immutable sandbox observations during its bounded revision."""
from contextvars import ContextVar
from copy import deepcopy

from .answer_delivery import digest

_proofs = ContextVar('revision_proofs', default=None)
_AUDITS = ('cli_verification', 'sqlite_observation')


def _identity(source, binding):
    return digest([binding, {k: v for k, v in source.items() if k not in _AUDITS}])


def revised_event(make_event, query, answer, previous):
    """Only the synchronous re-collection of this same answer may see the receipts."""
    payload = previous['payload']
    proofs = {}
    for source in payload.get('native_result_sources', []):
        if source.get('evidence_scope') != 'sandbox_derived_artifacts':
            continue
        for binding in payload.get('native_bindings', []):
            if binding.get('token') and binding.get('step_id') == source.get('step_id'):
                receipts = {k: source[k] for k in _AUDITS if source.get(k)}
                if receipts:
                    proofs[_identity(source, binding)] = deepcopy(receipts)
    token = _proofs.set(proofs)
    try:
        return make_event(query, answer)
    finally:
        _proofs.reset(token)


def reuse_proofs(source, binding):
    """Keep exact evidence paths so the normal hash checks cover both replies."""
    previous = _proofs.get()
    if not previous or not binding.get('token'):
        return False
    proofs = previous.get(_identity(source, binding))
    if not proofs:
        return False
    source.update(deepcopy(proofs))
    return True

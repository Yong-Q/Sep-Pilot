import copy
import hashlib

import pytest

from agents.answer_delivery import source_references, sources_unchanged
from agents.revision_proofs import revised_event, reuse_proofs


@pytest.mark.parametrize('change', ['none','binding','inputs','bytes','script','token','exception'])
def test_correction_cannot_lose_or_substitute_sandbox_proofs(tmp_path, change):
    p = tmp_path/'replay.json'
    p.write_bytes(b'old')
    fact = dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    source = dict(step_id='table', evidence_scope='sandbox_derived_artifacts',
                  inputs=['A'], script='hash', cli_verification={'receipt': fact},
                  sqlite_observation={'output': fact})
    binding = dict(step_id='table', token='t', attempt_id='a')
    event = dict(payload=dict(native_result_sources=[source], native_bindings=[binding]))
    clean = {k:v for k,v in source.items() if k not in ('cli_verification','sqlite_observation')}
    before = copy.deepcopy(event)
    def make(query, answer):
        if change == 'exception':
            raise ValueError('fixture')
        now, stage = dict(clean), dict(binding)
        if change in ('inputs','script'):
            now[change] = 'new'
        if change == 'binding':
            stage['attempt_id'] = 'new'
        if change == 'token':
            stage['token'] = None
        if change == 'bytes':
            p.write_bytes(b'new')
        ok = reuse_proofs(now,stage)
        assert ok == (change in ('none','bytes'))
        if ok:
            assert now == source
            assert sources_unchanged(source_references(event)) == (change=='none')
            now['cli_verification'].clear()
        return now
    if change=='exception':
        with pytest.raises(ValueError):
            revised_event(make,'q','a',event)
    else:
        revised_event(make,'q','a',event)
    assert event == before
    assert not reuse_proofs(clean,binding)

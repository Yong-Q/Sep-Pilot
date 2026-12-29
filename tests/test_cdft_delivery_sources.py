from pathlib import Path
import hashlib

import pytest

from agents.answer_delivery import source_references, sources_unchanged
from agents.scientific_review import cdft_delivery_source


def test_native_relative_input_is_anchored_in_review_copy(tmp_path):
    work = tmp_path/'work'
    original = tmp_path/'prepared'
    work.mkdir()
    original.mkdir()
    (original/'A.dat').write_bytes(b'original')
    (work/'results.csv').write_bytes(b'measured')
    source = dict(method_facts=dict(cdft_native=dict(work_dir=str(work),
        collected_csv_sha256=hashlib.sha256(b'measured').hexdigest(),
        original_input_facts=dict(inputs=[dict(path='A.dat',sha256=hashlib.sha256(b'original').hexdigest())]))))
    node = dict(effective_arguments={'input_dir': str(original)}, result={'work_dir': str(work)})
    verified = cdft_delivery_source(source, node, tmp_path)
    refs = source_references({'payload': {'native_result_sources': [verified]}})
    assert len(refs) == 2 and sources_unchanged(refs)
    inputs = source['method_facts']['cdft_native']['original_input_facts']['inputs']
    assert inputs[0]['path'] == 'A.dat'
    (work/'results.csv').write_bytes(b'changed')
    assert not sources_unchanged(refs)
    for bad in ('../A.dat', '/A.dat', 'sub/A.dat', '..'):
        inputs[0]['path'] = bad
        with pytest.raises(ValueError):
            cdft_delivery_source(source, node, tmp_path)


def test_misplaced_review_advice_does_not_change_verdict_or_allow_invalid_payload():
    from agents.scientific_review import normalize_review_envelope
    from agents.registry import get_registry
    registry = get_registry()
    raw = dict(next_action='verified_complete', reason='review complete', evidence_refs=['receipt'],
               scientific_review=dict(passed=False, issues=['mismatch'], suggested_changes=[{'action':'check'}]))
    result = normalize_review_envelope(raw)
    assert not registry.validate_params('supervisor_decision', result)
    assert result['scientific_review'] == {'passed':False, 'issues':['mismatch']}
    assert 'suggested_changes' in raw['scientific_review']
    conflict = dict(raw, suggested_changes=[])
    assert registry.validate_params('supervisor_decision', normalize_review_envelope(conflict))
    raw['scientific_review'].pop('passed')
    assert registry.validate_params('supervisor_decision', normalize_review_envelope(raw))

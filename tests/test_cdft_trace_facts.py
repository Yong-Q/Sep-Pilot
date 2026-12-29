"""Printed scalar behavior is independent of scientific or optimizer convergence."""
import pytest

from agents.cdft_result_facts import _minimization_trace, _outputs
from tests.test_cdft_result_facts import fixture, inspect


def test_oscillating_trace_has_no_optimizer_claim(tmp_path):
    root, work, run = fixture(tmp_path)
    (run/'solver.log').write_text('0.03\nstart minimization\n .00074\n .00072\n .0007226\n'
                                  '7.226e-4\n.0007226\nplan free ok\n')
    facts = inspect(root, work)
    native = facts['materials']['a']
    trace = native['minimization_trace']
    assert trace['samples'] == 5 and trace['equal_tail_samples'] == 3
    assert trace['increases'] == trace['decreases'] == 1
    assert not trace['nonincreasing'] and not trace['nondecreasing']
    assert trace['first_printed'] == '.00074' and trace['last_printed'] == '.0007226'
    assert trace['last_matches_total_density']
    assert native['native_convergence'] is facts['scientific_convergence'] is None


def test_smooth_series_does_not_override_optimizer_failure(tmp_path):
    root, work, run = fixture(tmp_path)
    (run/'solver.log').write_text('start minimization\n2\n1\n1\nTermination status: 7\n'
                                  'maximum norm for gradient: 0.2\n')
    native = inspect(root, work)['materials']['a']
    assert native['minimization_trace']['nonincreasing']
    assert not native['minimization_trace']['last_matches_total_density']
    assert native['native_convergence'] is False


@pytest.mark.parametrize('text', ['1\n2', 'start minimization\n1',
    'start minimization\n1\n2\nstart minimization\n3\n4',
    'start minimization\n1\n2\nNaN', 'start minimization\n1\n2\n1e999',
    'start minimization\n1\n2\nother\n3'])
def test_incomplete_or_ambiguous_series_is_omitted(text):
    assert _minimization_trace(text, None) is None


def test_input_receipt_mismatch_suppresses_trace(tmp_path):
    root, work, run = fixture(tmp_path)
    (run/'solver.log').write_text('start minimization\n1\n2')
    (run/'execution.json').write_text('{}')
    native = inspect(root, work)['materials']['a']
    assert native['errors'] and 'minimization_trace' not in native


def test_density_unit_explanation_is_conditional_on_native_numbers():
    raw = b'Molecule Average_density(mol/L)\n1 0.253591 (100%)\n total density: 0.000152738'
    facts = _outputs(raw, ['CH4'])
    assert facts['components']['CH4']['density_mol_L'] == 0.253591
    assert facts['total_density_molec_A3'] == 0.000152738
    assert '6.023e23' in facts['density_conversion_note']
    assert 'density_conversion_note' not in _outputs(raw.replace(b'0.253591', b'0.253627'), ['CH4'])

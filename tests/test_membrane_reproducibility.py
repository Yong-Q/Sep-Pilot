"""Two-port pose and build isolation checks. No solver or accelerator needed."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools import membrane_inverse as inverse


@pytest.mark.parametrize('dst', [
    [1, 0, 0], [-1, 0, 0], [0, -1, 0], [0.4, 0.3, -1.9], [-1, 1e-14, 0]
])
def test_two_port_rotation_is_proper_and_preserves_axis(dst):
    a = np.array([[-1., 0., 0.], [1., 0., 0.]])
    b = np.outer([-1., 1.], dst / np.linalg.norm(dst))
    U, error = inverse._two_port_orientation(b, a)
    assert error < 1e-12
    np.testing.assert_allclose(a @ U, b, atol=1e-12)
    np.testing.assert_allclose(U.T @ U, np.eye(3), atol=1e-12)
    assert np.linalg.det(U) == pytest.approx(1)


def test_ill_conditioned_perturbation_cannot_twist_linker():
    original = np.outer([-1., 1.], [1., 0., 0.])
    target = np.outer([-1., 1.], [0., 1., 0.])
    expected = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    for eps in [0., 1e-15, -1e-15]:
        observed = target.copy()
        observed[1, 2] += eps
        U, _ = inverse._two_port_orientation(observed, original)
        np.testing.assert_allclose(U, expected, atol=1e-12)


@pytest.mark.parametrize('bad', [np.zeros((2, 3)), np.full((2, 3), np.nan)])
def test_invalid_ports_fail_closed(bad):
    with pytest.raises(ValueError, match='connection points'):
        inverse._two_port_orientation(bad, np.array([[-1., 0., 0.], [1., 0., 0.]]))


def test_worker_environment_is_scoped_and_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '8')
    monkeypatch.setenv('PYTHONHASHSEED', 'random')
    def inspect(command, **kwargs):
        assert command[2] == str(Path(inverse.__file__).resolve())
        assert command[3] == '--assemble'
        binding = json.loads(Path(command[-1]).read_text())
        env = kwargs['env']
        assert env['OPENBLAS_NUM_THREADS'] == '1'
        assert env['PYTHONHASHSEED'] == str(binding['assembly_profile']['rng_seed'])
        assert binding['assembly_profile']['physical_validation'] is False
        if os.uname().machine == 'x86_64':
            assert env['OPENBLAS_CORETYPE'] == binding['assembly_profile']['openblas_coretype']
        inverse._save(Path(binding['result']), {'records': [], 'failures': []})
    monkeypatch.setattr(inverse.subprocess, 'run', inspect)
    inverse._build(tmp_path, tmp_path, {'requests': []})
    assert os.environ['OPENBLAS_NUM_THREADS'] == '8'
    assert os.environ['PYTHONHASHSEED'] == 'random'

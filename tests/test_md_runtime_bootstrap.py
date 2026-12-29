"""Configured deployment libraries reach subprocesses without replacing MPI paths."""
import importlib.util
from pathlib import Path
import sys


def test_md_batch_bootstrap_preserves_module_libraries_and_adds_configured_runtime(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'tools/md_runtime.py'
    spec = importlib.util.spec_from_file_location('md_library_runtime', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    interface = tmp_path / 'interface'
    interface.write_text('#!' + sys.executable + '\nimport os\n'
                         'print(os.environ["LD_LIBRARY_PATH"], flush=True)\nraise SystemExit(7)\n')
    interface.chmod(0o700)
    mpi = tmp_path / 'mpirun'
    mpi.write_text('#!' + sys.executable + '\nraise SystemExit(98)\n')
    mpi.chmod(0o700)
    source = tmp_path / 'input.cif'; source.write_text('synthetic fixture')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/module/mpi/lib')
    result = module.run(str(source), str(tmp_path / 'work'), executable='/bin/true',
                        interface_executable=str(interface), mpi_executable=str(mpi), n_procs=1,
                        library_path='/configured/environment/lib')
    assert result['success'] is False
    assert 'exit status 7' in result['error']
    assert (tmp_path / 'work/interface.log').read_text().strip() == '/module/mpi/lib:/configured/environment/lib'


def test_mpi_probe_is_worker_local_and_preserves_configured_launcher(tmp_path,monkeypatch):
    from tools import md_runtime
    from types import SimpleNamespace
    calls=[]
    def run(argv,**kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0,stdout="HYDRA build details",stderr="")
    monkeypatch.setattr(md_runtime.subprocess,'run',run)
    env={'LD_LIBRARY_PATH':'/chosen/lib'}
    assert md_runtime._mpi_preflight('/path/custom_launcher',env)['checked'] is False
    assert not calls
    assert md_runtime._mpi_preflight('/chosen/mpiexec.hydra',env)['checked']
    assert calls==[['/chosen/mpiexec.hydra','--version']]
    assert env['LD_LIBRARY_PATH']=='/chosen/lib'


def test_mpi_never_aliases_unavailable_slurm_version(tmp_path,monkeypatch):
    from tools import md_runtime
    import pytest
    from types import SimpleNamespace
    (tmp_path/'libslurm.so.45').write_bytes(b'not a library')
    (tmp_path/'libslurm.so.44').symlink_to(tmp_path/'libslurm.so.45')
    monkeypatch.setattr(md_runtime.subprocess,'run',lambda *a,**kw:SimpleNamespace(
        returncode=127,stderr='libslurm.so.44: cannot open shared object file'))
    env={}
    with pytest.raises(RuntimeError,match='libslurm.so.44'):
        md_runtime._mpi_preflight('/chosen/mpiexec.hydra',env,slurm_lib=tmp_path)
    assert not env

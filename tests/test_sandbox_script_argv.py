"""Generated analyses may expose optional positional arguments for later CLI reuse."""
import json

from tests.test_data_sandbox import owned, run


def test_argparse_sees_no_worker_arguments(tmp_path):
    root, source = owned(tmp_path)
    result = run(root, source, """
import argparse, json, sys
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('source', nargs='?', default='/inputs/T1.csv')
parser.add_argument('target', nargs='?', default='/output/data.json')
args = parser.parse_args()
assert Path(args.source).read_text().startswith('x,y')
assert sys.argv == ['/code/script.py']
assert getattr(sys, 'orig_argv', [None, *sys.argv])[1:] == sys.argv
Path(args.target).write_text(json.dumps({'argv': sys.argv}))
""", [{'name':'data.json','format':'json'}])
    assert result['ok'] and result['exit_code']==0 and result['sandbox']['os_isolated']
    assert json.loads((root/'attempt/artifacts/data.json').read_text())=={'argv':['/code/script.py']}

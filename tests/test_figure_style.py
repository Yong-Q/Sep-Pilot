import hashlib
import json
from pathlib import Path

from PIL import Image

from agents.figure_authoring import author_figures
from agents.figure_style import figure_style
from agents.plot_sandbox import plot_result_code
from tests.fixture_figure_authoring import packet


def test_project_style_reaches_author_before_code_and_survives_repair(packet):
    root = Path(packet['root'])
    attempts = []

    def model(phase, request):
        assert phase == 'plot'
        assert request['figure_style'] == figure_style()
        attempts.append(request)
        request['figure_style']['colors']['ink'] = 'red'
        return {'actor': 'analyst', 'call_id': 'test', 'plot': {
            'script': 'x =', 'table_ids': ['T1'], 'rationale': '', 'limitations': []}}

    author_figures(packet, root / 'figures', model_call=model, sandbox_call=lambda _: None,
                   control_valid=lambda: True, max_attempts=2)
    assert len(attempts) == 2


def test_real_plot_sandbox_style_and_overrides(packet):
    root = Path(packet['root'])
    script = """
import json
from pathlib import Path
import matplotlib.pyplot as plt
style = json.loads(Path('/inputs/figure_style.json').read_text())
assert style['colors']['adsorption'] == '#AF265F'
assert plt.rcParams['axes.edgecolor'] == style['colors']['axis']
assert plt.rcParams['axes.linewidth'] == style['line_pt']['axis']
assert plt.rcParams['legend.frameon'] is False
fig, ax = plt.subplots(figsize=(3, 2))
ax.plot([1, 2], [3, 4], color='black')
fig.savefig('/output/default.png')
fig.savefig('/output/custom.png', dpi=120)
fig.set_size_inches(10, 3)
fig.savefig('/output/wide.png')
"""
    out = root / 'attempt'
    response = plot_result_code(script, [{'path': str(root / 'actual.csv')}], str(out), owned_root=root)
    assert response['ok'], response
    raw = (out / 'inputs/figure_style.json').read_bytes()
    assert json.loads(raw) == figure_style()
    assert response['figure_style']['sha256'] == hashlib.sha256(raw).hexdigest()
    assert 'agents/figure_style.py' in response['implementation_files']
    for name, width in [('default', 1500), ('custom', 360), ('wide', 3850)]:
        with Image.open(out / (name + '.png')) as image:
            assert image.width == width



def test_editable_exports_use_same_style_without_preloading_plotting(packet):
    root = Path(packet['root'])
    script = """
import sys, runpy, json
from pathlib import Path
assert 'matplotlib' not in sys.modules
style = json.loads(Path('/inputs/figure_style.json').read_text())
runpy.run_path('/code/figure_style.py')['apply_style'](style)
from matplotlib import pyplot as plt
import csv
data = list(csv.DictReader(open('/inputs/table0.csv')))
fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.bar([r['material'] for r in data], [float(r['loading_mol_kg']) for r in data],
       color=style['colors']['adsorption'])
ax.set_ylabel('Loading (mol/kg)')
fig.savefig('/output/example.svg')
fig.savefig('/output/example.pdf')
"""
    out = root / 'vector'
    result = plot_result_code(script, [{'path': str(root / 'actual.csv')}], str(out),
        owned_root=root, _mode='data', _owner=packet['owner'],
        _declared_outputs=[{'name': 'example.' + suffix, 'format': 'file'} for suffix in ('svg', 'pdf')])
    assert result['ok'], result
    assert result['figure_style']['scope'] == 'available_on_request'
    svg = (out / 'artifacts/example.svg').read_text()
    assert '<text' in svg and '#af265f' in svg.lower()
    assert (out / 'artifacts/example.pdf').read_bytes().startswith(b'%PDF-')

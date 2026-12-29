import hashlib
from copy import deepcopy

import pytest

from agents.table_preservation import compare_csv, compare_extensions, extension_history
from agents.csv_export_edit import _table_delta


def test_value_methods_in_approved_ranking_survive_extension():
    source = """import csv
def rank(values):
    ordered = sorted(values)
    return [ordered.index(v) for v in values]
with open('/inputs/t.csv') as f:
    data = [r['v'] for r in csv.DictReader(f)]
with open('/output/out.csv','w') as f:
    writer = csv.writer(f)
    writer.writerow(['rank'])
    for r in rank(data):
        writer.writerow([r])
"""
    original = dict(script=source, input_files=[dict(format='csv',input_id='t')],
                    declared_outputs=[dict(format='csv',name='out.csv',required_columns=['rank'])])
    changed = deepcopy(original)
    changed['declared_outputs'][0]['required_columns'].append('extra')
    changed['script'] = source.replace("['rank']", "['rank', 'extra']").replace('[r]', '[r, r+1]')
    assert _table_delta(deepcopy(original), deepcopy(changed), 'extra')
    for mutation in ('ordered.clear()', 'ordered.index(v+1)', 'ordered.unlink()'):
        bad = deepcopy(changed)
        bad['script'] = bad['script'].replace('ordered.index(v)', mutation)
        with pytest.raises(ValueError):
            _table_delta(deepcopy(original), bad, 'extra')


@pytest.mark.parametrize('data', [
    b'id,x,v\nb,4,1\na,3,1\n', b'id,x,v\na,4,0\nb,3,1\n', b'id,x,v\na,4,1\n',
    b'id,x,v\na,4,1\nb,3,1\nc,4,1\n', b'id,x,x\na,2,1\nb,3,1\n',
    b'id,x,v\na,2,1\nc,3,1\n', b'id,x,v\na,2,1\nb,3\n'])
def test_changed_key_value_count_or_order_rejected(data):
    with pytest.raises((ValueError, StopIteration)):
        compare_csv(b'id,v\na,1\nb,1\n', data, 'x')


def test_every_previous_extension_is_checked_across_an_unrelated_revision():
    def args(n):
        return dict(script=str(n), network_access=False, input_files=[dict(format='csv')], output_dir='out')
    def step(n):
        return dict(step_id='t', tool='run_analysis_sandbox', arguments=args(n),
                    table_extension_version={1:None, 2:2, 3:4}[n])
    def history(v,n,edited):
        edit = dict(step_id='t',plan_version=v,preserve_table={'name':'x'}) if edited else {}
        return dict(version=v, steps=[step(n)],table_extension=edit)
    line = dict(plan_version=4,steps=[step(3)],plan_history=[
        history(1,1,True), history(2,2,False), history(3,2,True)])
    assert [a['script'] for a,_ in extension_history(line,4,'t',args(3))] == ['2','1']
    line['plan_history'].pop(0)
    with pytest.raises(ValueError):
        extension_history(line,4,'t',args(3))


@pytest.mark.parametrize('bad', ['none','changed_value','source_replaced','online','stale_digest'])
def test_byte_checked_offline_replay_before_publication(tmp_path, bad):
    root=tmp_path/'runs/u/c'
    root.mkdir(parents=True)
    digest=lambda b: hashlib.sha256(b).hexdigest()
    def receipt(name, raw):
        f=root/name
        f.write_bytes(raw)
        return dict(ok=True, exit_code=0, sandbox=dict(network=False,os_isolated=True),
                    inputs=[dict(source_path='s',sha256='new'if bad=='source_replaced'else 'old',bytes=1)],
                    artifacts=[dict(name='x.csv',path=str(f),sha256=digest(raw))])
    before=receipt('original.csv', b'id,val\nA,2\n')
    after=receipt('edited.csv', b'id,val,new\nA,0,3\n' if bad=='changed_value' else b'id,val,new\nA,2,3\n')
    if bad=='online':before['sandbox']['network']=True
    if bad=='stale_digest':after['artifacts'][0]['sha256']='bad'
    args=dict(network_access=False,input_files=[dict(format='csv')],script='previous')
    proof=dict(column='new',name='x.csv',script_sha256=digest(b'previous'),supplied_source=dict(path='s',sha256='old'))
    checked=compare_extensions(root,[(args,proof)],after,lambda prior:before)
    assert checked['ok']==(bad=='none')


@pytest.mark.parametrize('mutation', ['none', 'foreign', 'traversal', 'variable', 'format', 'write', 'shadow'])
def test_named_csv_mount_requires_every_call_target_to_be_owned(mutation):
    from agents.csv_export_edit import _table_labels
    code = """import csv
from pathlib import Path
def read_rows(tag):
    with Path(f'/inputs/{tag}.csv').open('r') as f:
        return list(csv.DictReader(f))
rows = read_rows('one') + read_rows('two')
keys = set()
for row in rows:
    keys.add(row['material'])
with open('/output/join.csv', 'w') as f:
    csv.writer(f).writerows(rows)
"""
    if mutation == 'foreign': code += "read_rows('other')"
    if mutation == 'traversal': code += "read_rows('../one')"
    if mutation == 'variable': code += "read_rows(extra)"
    if mutation == 'format': code = code.replace('{tag}', '{tag:>4}')
    if mutation == 'write': code = code.replace("open('r')", "open('w')")
    if mutation == 'shadow': code = code.replace('    with Path', "    tag='other'\n    with Path")
    args = dict(script=code, input_files=[dict(format='csv')], declared_outputs=[dict(format='csv')])
    params = args, {'/inputs/one.csv','/inputs/two.csv'}, {'/output/join.csv'}
    if mutation == 'none':
        _table_labels(*params)
    else:
        with pytest.raises(ValueError):
            _table_labels(*params)


@pytest.mark.parametrize('expression,accepted', [
    ("row['specific'] = 2", True),
    ("row.update(specific=2)", True),
    ("print(row['specific'])", False),
    ("print('specific')", False),
    ("row['other'] = 2", False),
])
def test_record_derived_header_needs_a_new_written_field(expression, accepted):
    script = """import csv
with open('/inputs/table.csv') as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    row['initial'] = 1
with open('/output/out.csv', 'w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
"""
    before = dict(script=script, input_files=[dict(format='csv',input_id='table')],
                  declared_outputs=[dict(format='csv',name='out.csv',required_columns=['initial'])])
    after = deepcopy(before)
    after['script'] = script.replace("row['initial'] = 1", "row['initial'] = 1\n    "+expression)
    after['declared_outputs'][0]['required_columns'].append('specific')
    assert _table_delta(before, after, 'specific') == accepted


@pytest.mark.parametrize('request_rank,extras,accepted', [
    (False, ['volume', 'volume_rank'], False),
    (True, ['volume', 'volume_rank'], True),
    (True, ['volume', 'other'], False),
    (True, ['volume', 'volume_rank', 'other'], False),
])
def test_metric_and_companion_rank_require_a_ranking_request(request_rank, extras, accepted):
    code = """import csv
from fractions import Fraction
with open('/inputs/t.csv') as f:
    rows = list(csv.DictReader(f))
columns = ['material','q']
with open('/output/out.csv', 'w') as f:
    csv.DictWriter(f,fieldnames=columns).writerows(rows)
"""
    cols = ['material','q']
    left = dict(script=code,input_files=[dict(format='csv',input_id='t')],
                declared_outputs=[dict(format='csv',name='out.csv',required_columns=cols)])
    right = deepcopy(left)
    right['declared_outputs'][0]['required_columns'] += extras
    right['script'] = code.replace("['material','q']", repr(cols + extras))
    assert _table_delta(left, right, 'volume', ranking=request_rank) is accepted


def test_companion_rank_preserves_original_values_and_order():
    old = b'id,value\na,2\nb,4\n'
    new = b'id,ratio,value,ratio_rank\na,2,2,1\nb,1,4,2\n'
    assert compare_csv(old, new, ['ratio','ratio_rank']) == 2
    for invalid in (new.replace(b'a,2,2',b'a,2,3'), new.replace(b',ratio_rank',b',other')):
        with pytest.raises(ValueError):
            compare_csv(old, invalid, ['ratio','ratio_rank'])


@pytest.mark.parametrize('method,ok', [('__getitem__',True),('__delitem__',False),('__getattribute__',False)])
def test_sort_key_can_only_read_mapping(method,ok):
    from agents.csv_export_edit import _table_labels
    code = """import csv, json
from pathlib import Path
with open('/inputs/t.csv') as f:
    items = {r['material']:r['q'] for r in csv.DictReader(f)}
order = sorted(items,key=items.METHOD)
Path('/output/rank.json').write_text(json.dumps(order))
""".replace('METHOD',method)
    args = dict(script=code,input_files=[dict(format='csv')],declared_outputs=[dict(format='json')])
    if ok:
        _table_labels(args,{'/inputs/t.csv'},{'/output/rank.json'})
    else:
        with pytest.raises(ValueError):
            _table_labels(args,{'/inputs/t.csv'},{'/output/rank.json'})


@pytest.mark.parametrize('expression,expected',[
    ("Path('/inputs', tag + '.csv')",'/inputs/one.csv'),
    ("Path('/inputs') / f'{tag}.csv'",'/inputs/one.csv'),
    ("'/inputs/' + tag + '.csv'",'/inputs/one.csv'),
    ("Path('/inputs', dynamic(tag))",None),
    ("Path('/inputs', '../one.csv')",None),
    ("Path('/inputs', '/output/one.csv')",None),
    ("f'{tag:>5}'",None),
])
def test_static_mount_path_construction(expression,expected):
    import ast
    from agents.csv_export_edit import _static_mount
    assert _static_mount(ast.parse(expression,mode='eval').body,'tag','one')==expected

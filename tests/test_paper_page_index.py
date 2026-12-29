"""Local PDF retrieval remains optional and isolated from the live RAG model."""
import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from agents import registry
from bimem_agent.knowledge import page_index


@pytest.fixture
def index(tmp_path, monkeypatch):
    corpus = tmp_path / 'papers'
    corpus.mkdir()
    a = corpus / 'a.pdf'
    a.write_bytes(b'%PDF-1')
    (corpus / 'duplicate.pdf').write_bytes(a.read_bytes())
    (corpus / 'b.PDF').write_bytes(b'%PDF-2')
    (corpus / 'link.pdf').symlink_to(tmp_path / 'foreign.pdf')
    (tmp_path / 'foreign.pdf').write_bytes(b'%PDF-3')
    (corpus / 'bad.pdf').write_bytes(b'rejected')
    db = tmp_path / 'paper index.sqlite'

    def pages(raw):
        assert raw in (b'%PDF-1', b'%PDF-2')
        return dict(title='test', truncated=False, pages=[
            dict(page=1, text='methane references adsorption'),
            dict(page=3, text='methane adsorption 2010 2011 2012 2013 2014 2015'
                 if raw == b'%PDF-1' else 'more'),
            dict(page=2, text='methane adsorp-\ntion in porous solids ' + 'materials ' * 200
                 if raw == b'%PDF-1' else 'other page')])

    monkeypatch.setattr(page_index, '_pages', pages)
    report = page_index.build_index(corpus, db)
    assert (report['documents'], report['pages'], len(report['skipped'])) == (2, 6, 2)
    assert db.stat().st_mode & 0o777 == 0o600
    monkeypatch.setenv('BIMEM_PAPER_INDEX', str(db))
    return db


def test_rank_phrase_before_scattered_words_and_deduplicate(index):
    hits = page_index.search_pages('methane adsorption')
    assert [h['file_path'] for h in hits] == ['a.pdf', 'b.PDF']
    assert hits[0]['page'] == 2 and hits[0]['anchor'] == 'page-2'
    assert hits[0]['sha256'] == hashlib.sha256(b'%PDF-1').hexdigest()
    assert 'methane adsorption' in hits[0]['text'] and len(hits[0]['text']) <= 420
    assert not hits[0]['fulltext_read'] and not hits[0]['scientific_claims_verified']
    assert page_index.search_pages('甲烷吸附', limit=1) == hits[:1]
    assert page_index.search_pages('unknown adsorption') == []
    assert page_index.search_pages('weather" OR * NEAR ()') == []


def test_snapshot_cannot_be_replaced_or_redirected(index, monkeypatch):
    before = index.read_bytes()
    with pytest.raises(ValueError):
        page_index.build_index(index.parent / 'papers', index)
    assert index.read_bytes() == before
    link = index.parent / 'link'
    link.symlink_to(index)
    corrupt = index.parent / 'invalid'
    corrupt.write_bytes(b'not sqlite')
    for path in [link, corrupt, Path('relative.db'), index.parent / 'missing']:
        monkeypatch.setenv('BIMEM_PAPER_INDEX', str(path))
        assert not page_index.search_pages('methane')
    assert not (index.parent / 'missing').exists()
    index.chmod(0o666)
    monkeypatch.setenv('BIMEM_PAPER_INDEX', str(index))
    assert not page_index.search_pages('methane')


def test_page_hits_are_not_verified_claims(index):
    params = dict(query='methane adsorption', n_results=1, web_fallback=False)
    result = registry._exec_rag(params)
    assert result['coverage'] == ['rag'] and not result['evidence_complete']
    assert not result['bibliographic_only']
    assert len(result['results']) == 1 and result['results'][0]['source'] == 'local_pdf_page'
    with patch.object(registry, '_web_literature', return_value={'results': [{'title': 'web'}]}):
        both = registry._exec_rag(dict(params, require_both=True))
        assert both['coverage'] == ['rag', 'web'] and not both['evidence_complete']
        with patch.object(page_index, 'search_pages', side_effect=AssertionError):
            assert registry._exec_rag(dict(params, web_only=True))['results'] == both['web']


def test_model_requires_explicit_opt_in(index, monkeypatch):
    monkeypatch.delenv('BIMEM_PAPER_INDEX')
    params = dict(query='xyzyx987654', web_fallback=False, index_path=str(index))
    with patch('bimem_agent.legacy_bridge.subprocess.run') as run:
        assert not registry._exec_rag(params)['ok']
        run.assert_not_called()
    with patch('bimem_agent.legacy_bridge.run_literature_rag', return_value={'hits': [{'score': .9}]}) as legacy:
        assert registry._exec_rag(dict(params, use_legacy_rag=True))['ok']
        assert legacy.call_args.kwargs['allow_model'] is True
    for limit in [0, 5000, True, 'seven']:
        assert 'error' in registry._exec_rag(dict(params, n_results=limit))

"""Build an operator-owned PDF snapshot offline. Queries only read the configured database."""
from __future__ import annotations

from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata

from .retriever import _STOPWORDS

MAX_PDF = 32 * 1024**2
MAX_INDEX = 256 * 1024**2
VERSION = 1
# Common Chinese search terms for the predominantly English local corpus.
_ALIASES = {
    '二氧化碳': 'co2', '甲烷': 'methane', '乙烯': 'ethylene', '乙烷': 'ethane',
    '膜分离': 'membrane separation', '渗透率': 'permeability', '吸附': 'adsorption',
    '扩散': 'diffusion', '选择性': 'selectivity', '分子模拟': 'molecular simulation',
    '机器学习': 'machine learning', '力场': 'force field',
}


def _pages(raw):
    # Reuse the bounded PDF worker. Never import PDF or embedding backends in the server.
    worker = Path(__file__).resolve().parents[2] / 'agents/scientific_document_worker.py'
    parser = importlib.util.find_spec('pypdf')
    location = str(Path(parser.origin).resolve().parent.parent) if parser and parser.origin else ''
    result = subprocess.run([sys.executable, '-I', '-B', str(worker), '1', '200', '500000', location],
                            input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=16,
                            env={'PATH':'/usr/bin:/bin', 'LANG':'C.UTF-8', 'OPENBLAS_NUM_THREADS':'1'})
    if result.returncode or len(result.stdout) > 4 * 1024**2:
        raise ValueError('PDF extraction failed or exceeded limit')
    parsed = json.loads(result.stdout)
    if not parsed.get('ok') or parsed.get('document_type') != 'pdf':
        raise ValueError('PDF text unavailable')
    return parsed


def _clean(text):
    text = unicodedata.normalize('NFKC', text).replace('\x00', ' ')
    return ' '.join(re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])', '', text).split())


def build_index(corpus, output):
    """Create a private immutable snapshot, never replacing an existing database."""
    from agents.workload_context import _read_regular
    corpus, output = Path(os.path.abspath(corpus)), Path(os.path.abspath(output))
    if corpus.resolve(strict=True) != corpus or not corpus.is_dir():
        raise ValueError('Require a real operator corpus directory')
    if output.parent.resolve(strict=True) != output.parent or output.exists() or output.is_symlink():
        raise ValueError('Choose an unused index path under an existing real directory')
    files = []
    for count, path in enumerate(corpus.rglob('*'), 1):
        if count > 10000:
            raise ValueError('Corpus tree exceeds limit')
        if path.suffix.lower() == '.pdf' and not path.is_symlink() and path.is_file():
            files.append(path)
    if not 1 <= len(files) <= 512:
        raise ValueError('Require 1–512 PDF files')
    report = dict(documents=0, pages=0, skipped=[], truncated=0)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / 'pages.sqlite'
        with closing(sqlite3.connect(stage)) as db, db:
            db.execute(f'PRAGMA user_version={VERSION}')
            db.execute('PRAGMA max_page_count=65536')
            db.execute('CREATE VIRTUAL TABLE pages USING fts5(body, title UNINDEXED, file UNINDEXED, '
                       'page UNINDEXED, digest UNINDEXED)')
            seen = set()
            for path in sorted(files):
                rel = str(path.relative_to(corpus))
                try:
                    raw, sha = _read_regular(path, limit=MAX_PDF)
                    if sha in seen or not raw.startswith(b'%PDF-'):
                        raise ValueError('Duplicate or invalid document')
                    doc = _pages(raw)
                    title = _clean(doc.get('title') or path.stem)[:256]
                    records = [(_clean(p['text'])[:48000], title, rel, p['page'], sha)
                               for p in doc['pages'] if p['text'].strip()]
                    if not records:
                        raise ValueError('No extractable pages')
                except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    report['skipped'].append({'file': rel, 'reason': type(exc).__name__})
                    continue
                db.executemany('INSERT INTO pages VALUES (?,?,?,?,?)', records)
                seen.add(sha)
                report['documents'] += 1
                report['pages'] += len(records)
                report['truncated'] += int(doc['truncated'] or any(len(p['text']) > 48000 for p in doc['pages']))
            if not report['pages']:
                raise ValueError('No searchable PDF text found')
        if stage.stat().st_size > MAX_INDEX:
            raise ValueError('Index exceeds size limit')
        stage.chmod(0o600)
        os.link(stage, output)
    return report


def _likely_bibliography(row):
    # Downrank, never discard, pages dense with publication dates or DOI links.
    text = row[-1]
    return text.count("doi.org/") >= 6 or len(re.findall(r'\b(?:19|20)\d{2}\b', text)) >= 6


def search_pages(query: str, *, limit=5) -> list[dict]:
    """Read only an operator-configured snapshot, never a user-provided filesystem path."""
    configured = os.environ.get('BIMEM_PAPER_INDEX')
    if not configured or not isinstance(query, str) or type(limit) is not int or limit < 1:
        return []
    original = text = _clean(query[:1024]).casefold()
    for zh, en in _ALIASES.items():
        text = text.replace(zh, f' {en} ')
    terms = [t for t in re.findall(r'[a-z0-9]{2,48}|[\u3400-\u9fff]{2,48}', text)
             if t not in _STOPWORDS]
    words = list(dict.fromkeys(terms))[:12]
    if not words:
        return []
    tokens = ['"' + word + '"' for word in words]
    expressions = ['"' + ' '.join(words) + '"', ' AND '.join(tokens)]
    if text != original and re.fullmatch(r'[\u3400-\u9fff]{2,48}', original):
        expressions.insert(0, f'"{original}"')
    # For longer questions allow matching a pair, never a lone generic term.
    if len(tokens) > 2:
        expressions.append(' OR '.join(f'({a} AND {b})' for a, b in zip(tokens, tokens[1:])))
    try:
        path = Path(configured)
        info = path.lstat()
        if (not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISREG(info.st_mode)
                or not 0 < info.st_size <= MAX_INDEX or info.st_mode & 0o022
                or info.st_uid not in {os.getuid(), 0}):
            return []
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True, timeout=.1)) as db:
            db.execute('PRAGMA query_only=ON')
            db.execute('PRAGMA trusted_schema=OFF')
            deadline = time.monotonic() + .4
            db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            if db.execute('PRAGMA user_version').fetchone()[0] != VERSION:
                return []
            # Quoted terms prevent user FTS operators. Rank exact conjunctions first.
            hits, seen = [], set()
            for expression in dict.fromkeys(expressions):
                rows = db.execute("SELECT file, page, digest, title, snippet(pages,0,'','',' … ',36), substr(body,1,8000) "
                                  "FROM pages WHERE pages MATCH ? ORDER BY rank, file, page LIMIT 48",
                                  (expression,))
                for filename, page, sha, title, excerpt, _ in sorted(rows, key=_likely_bibliography):
                    if sha in seen:
                        continue
                    seen.add(sha)
                    hits.append(dict(source='local_pdf_page', title=title[:256], file_path=filename,
                                     document_id='sha256:' + sha, sha256=sha, page=page, anchor=f'page-{page}',
                                     text=excerpt[:420], evidence_level='indexed_page_excerpt',
                                     fulltext_read=False, scientific_claims_verified=False))
                    if len(hits) >= min(limit, 10):
                        return hits
            return hits
    except (OSError, sqlite3.Error, ValueError, TypeError, RuntimeError):
        return []


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('corpus', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    print(json.dumps(build_index(args.corpus, args.output), ensure_ascii=False))

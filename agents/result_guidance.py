"""Bounded, hash-verified on-demand user-provided figure/writing guidance."""
import hashlib
import json
import re
from pathlib import Path
from .raspa_assets import _read


def bundle_root():return Path(__file__).resolve().parents[1]/'.claude/skills'


def read_result_guidance(paths=None):
    root=bundle_root()
    raw,_=_read(root/'result-guidance-manifest.json')
    manifest=json.loads(raw)
    if not paths:
        return {'ok':True,'body_loaded':False,'default_backend':'python',
                'routers':['nature-figure/SKILL.md','nature-writing/SKILL.md'],
                'manifests':['nature-figure/manifest.yaml','nature-writing/manifest.yaml'],
                'guidance_file_count':len(manifest['files']),
                'license_status':manifest['license_status'],'execution_authority':False}
    if not isinstance(paths,list) or not 1<=len(paths)<=8 or len(set(paths))!=len(paths):raise ValueError('request 1..8 unique guidance paths')
    result=[];total=0
    for name in paths:
        if not isinstance(name,str) or Path(name).is_absolute() or '..'in Path(name).parts or name not in manifest['files']:raise ValueError('guidance path is not in the project bundle')
        raw,fact=_read(root/name);digest=hashlib.sha256(raw).hexdigest();total+=len(raw)
        expected=manifest['files'][name]
        if len(raw)>65536 or total>98304 or digest!=expected['sha256'] or len(raw)!=expected['bytes']:raise ValueError('guidance changed or exceeds bounded load')
        result.append({'path':name,'sha256':digest,'bytes':len(raw),'text':raw.decode('utf-8')})
    return {'ok':True,'body_loaded':True,'files':result,'execution_authority':False}


_FIGURE_DEFAULTS = (
    "nature-figure/static/core/contract.md",
    "nature-figure/static/core/stance.md",
    "nature-figure/static/fragments/backend/python.md",
)
_WRITING_DEFAULTS = (
    "nature-writing/static/core/stance.md",
    "nature-writing/static/core/workflow.md",
    "nature-writing/static/core/output-format.md",
)
_FIGURE_PAGES = (
    (r"可读性|看不清|乱码|缺字|重叠|色盲|字号|字体|误差棒|\b(?:legibility|readability|readable|overlap|glyphs?|fonts?|colorblind|error bars?)\b",
     "qa-contract.md"),
    (r"多图|多面板|分面|子图|排版|拼图|\b(?:multi[- ]?panel|panels|subplots?|facets?|gridspec|layout)\b",
     "figure-contract.md"),
    (r"雷达图|极坐标|散点图?|面积图|对数坐标|科学计数|\b(?:radar|polar|scatter|area chart|log[- ]?scale|scientific notation)\b",
     "chart-types.md"),
    (r"柱状图|柱形图|条形图|折线图|趋势线|共享图例|\b(?:bars|bar[- ]?(?:charts?|plots?|graphs?)|line (?:charts?|plots?)|trend lines?|shared legend)\b",
     "common-patterns.md"),
)
_WRITING_PAGES = (
    (r"讨论|解释|局限|分歧|不确定性|\b(?:discussion|interpretation|limitations?|uncertainty|disagreement)\b",
     "discussion.md"),
    (r"摘要|\babstract\b", "abstract.md"),
    (r"方法|实验步骤|\b(?:methods?|methodology|protocol)\b", "method.md"),
    (r"实验结果|消融|基准测试|\b(?:experiments?|ablation|benchmark)\b", "experiments.md"),
    (r"结论|\bconclusions?\b", "conclusion.md"),
    (r"引言|\bintroduction\b", "intro.md"),
)
_MAX_EXTRA_BYTES = 16 * 1024


def stage_guidance(phase, payload, reader):
    """Route only task metadata to fixed bundle pages. Never inspect raw source text or prior turns."""
    figure = phase in {"plot", "visual"}
    defaults = [*(_FIGURE_DEFAULTS if figure else _WRITING_DEFAULTS), "result-guidance/evidence-closure.md"]
    packet = payload.get("packet") or {}
    fields = [packet.get("title"), packet.get("instructions"), payload.get("brief")]
    sections = packet.get("section_titles")
    if isinstance(sections, list):
        fields.extend(sections[:16])
    text = "\n".join(value[:4096] for value in fields if isinstance(value, str))
    extra = []
    if re.search(r"图注|图题|\b(?:figure legends?|captions?)\b", text, re.I):
        extra.append("nature-figure/references/figure-legend-conventions.md")
    prefix = "nature-figure/references/" if figure else "nature-writing/static/fragments/section/"
    rules = _FIGURE_PAGES if figure else _WRITING_PAGES
    for pattern, name in rules:
        if len(extra) == 2:
            break
        if re.search(pattern, text, re.I):
            extra.append(prefix + name)
            # The two code libraries cover alternative chart families. Load at most one.
            if name == "chart-types.md":
                break
    requested = defaults + extra
    loaded = reader(requested)
    if not isinstance(loaded, dict) or loaded.get("ok") is not True:
        raise ValueError("writing guidance failed integrity verification")
    pages = loaded.get("files", [])
    if [page["path"] for page in pages] != requested:
        raise ValueError("Unexpected result guidance membership")
    if sum(len(page["text"].encode("utf-8")) for page in pages[len(defaults):]) > _MAX_EXTRA_BYTES:
        raise ValueError("Extra result guidance exceeds bounded load")
    return [{key: page[key] for key in ("path", "sha256", "text")} for page in pages]


def sandbox_guidance(names):
    """Resolve reviewed project IDs or manifest paths, preserving sandbox input order."""
    from .project_skills import SKILLS
    if not names:
        return []
    if (not isinstance(names, list) or len(names) > 8 or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names))):
        raise ValueError('Use up to eight distinct guidance paths or project skill IDs')
    paths = [name for name in names if name not in SKILLS]
    pages = read_result_guidance(paths)['files'] if paths else []
    indexed = {page['path']: page for page in pages}
    for name in names:
        if name in SKILLS:
            text = SKILLS[name].guide
            raw = text.encode('utf-8')
            indexed[name] = dict(path=name, text=text, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    if sum(page['bytes'] for page in indexed.values()) > 98304:
        raise ValueError('Sandbox guidance exceeds bounded load')
    return [indexed[name] for name in names]

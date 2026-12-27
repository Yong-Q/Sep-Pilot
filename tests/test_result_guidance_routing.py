"""Request-scoped guidance selection in the actual isolated model bridge."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types import TextBlock

from agents import result_guidance as guidance
from agents.config import AgentConfig
from agents.report_authoring_session import NativeReportModelBridge, ReportStageSession
from agents.state_io import apply_evidence_references, compact_checkpoint_evidence, write_checkpoint


@pytest.mark.parametrize("phase,text,expected", [
    ("plot", "分面展示分组柱形图", ["figure-contract.md", "common-patterns.md"]),
    ("plot", "Paired scatter plots", ["chart-types.md"]),
    ("visual", "请检查中文标签重叠及字号", ["qa-contract.md"]),
    ("plot", "Compare grouped bars at 1 bar", ["common-patterns.md"]),
    ("plot", "Compare uptake at 1 bar", []),
    ("review", "讨论研究局限和后续实验方法", ["discussion.md", "method.md"]),
    ("author", "Write a concise abstract and conclusion", ["abstract.md", "conclusion.md"]),
    ("author", "补充图注，说明图中不确定性", ["figure-legend-conventions.md", "discussion.md"]),
    ("author", "请给出结果", []),
])
def test_select_by_task_and_stage_only(phase, text, expected):
    payload = dict(packet=dict(instructions=text, sources=[{"untrusted_content": "散点图 讨论 图注"}]),
                   previous_draft="中文缺字，实验方法", previous_script="legend", required_output="abstract")
    pages = guidance.stage_guidance(phase, payload, guidance.read_result_guidance)
    assert len(pages) == 4 + len(expected)
    assert pages[3]["path"] == "result-guidance/evidence-closure.md"
    assert [Path(p["path"]).name for p in pages[4:]] == expected
    assert sum(len(p["text"].encode()) for p in pages[4:]) <= 16384
    for page in pages:
        assert hashlib.sha256(page["text"].encode()).hexdigest() == page["sha256"]


def test_bounded_selection_excludes_arbitrary_paths():
    payload = dict(packet=dict(title="../../secret.md", section_titles=["摘要", "方法", "结论", "引言"]),
                   brief="nature-figure/references/api.md")
    pages = guidance.stage_guidance("author", payload, guidance.read_result_guidance)
    assert [Path(p["path"]).name for p in pages[4:]] == ["abstract.md", "method.md"]


def test_extra_pages_are_checked_against_the_same_manifest(monkeypatch):
    original = guidance._read

    def tamper(path):
        raw, fact = original(path)
        return (raw + b"x", fact) if path.name == "common-patterns.md" else (raw, fact)

    monkeypatch.setattr(guidance, "_read", tamper)
    with pytest.raises(ValueError, match="changed"):
        guidance.stage_guidance("plot", {"brief": "柱形图"}, guidance.read_result_guidance)


def test_plot_uses_one_request_with_verified_layout_and_font_guidance(tmp_path):
    root = tmp_path / "runs/u/c"
    (root / "evidence").mkdir(parents=True)
    owner = dict(username="u", conv_id="c")
    paths = {phase: root / "workers" / phase / "session_checkpoint.json" for phase in ("plot", "visual")}
    requests = []

    def factory(phase):
        actor = ReportStageSession(config=AgentConfig(api_key="test", project_root=tmp_path))
        actor._evidence_root = root / "evidence"

        def checkpoint(saved, reason):
            saved["owner"] = dict(owner, step_id="figure", role="report_" + phase)
            references = compact_checkpoint_evidence(saved, root / "evidence")
            write_checkpoint(paths[phase], saved)
            apply_evidence_references(actor.memory, references)

        def provider(role):
            requests.append(actor._report_stage_request)
            response = dict(plot=dict(script="# test", input_ids=["J1"], rationale="fixture", limitations=[]))
            return SimpleNamespace(id="local-fixture", content=[TextBlock(type="text", text=json.dumps(response))])

        actor._on_checkpoint = checkpoint
        actor._call_api = provider
        return actor

    bridge = NativeReportModelBridge(root, owner, "a" * 64, actor_factory=factory, checkpoint_paths=paths,
                                     control_valid=lambda: True, guidance_reader=guidance.read_result_guidance)
    packet = dict(owner=owner, packet_sha256="a" * 64, report_step="figure", report_token="token")
    bridge("plot", dict(packet=packet, brief="分面并列显示柱形图"))
    assert len(requests) == bridge.model_responses == 1
    assert "FT2Font.get_charmap()" in requests[0]["system"]
    assert "outside mathtext" in requests[0]["system"]
    pages = json.loads(requests[0]["messages"][0]["content"])["guidance"]
    assert [Path(p["path"]).name for p in pages[4:]] == ["figure-contract.md", "common-patterns.md"]

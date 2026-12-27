"""Negative evidence must remain distinguishable from a claim of proof."""
import pytest

from agents.report_authoring import render_validated_draft
from tests.test_report_fact_pointer_diagnostics import packet


def render(source, text, claim="limitation"):
    source["independent_review_required"] = False
    block = dict(kind="narrative", text=text, source_ids=["S1"], claim_type=claim)
    return render_validated_draft(source, dict(blocks=[block]))


@pytest.mark.parametrize("text", [
    "来源仅给出点预测，未报告预测不确定度，重复次数和科学收敛状态均未知，物理验证尚未获证实。"
    "PNG 的图像核验覆盖图面呈现及其与来源数据的一致性。",
    "尚未证明其性能。",
    "这些数据不能证实真实吸附性能。",
    "该假设尚未得到独立实验证实。",
    "两套模型均未能证明这个假设。",
    "The mechanism has not yet been established.",
    "The model cannot prove this effect.",
    "The correlation has never been independently demonstrated.",
])
def test_explicit_limitation_is_preserved(tmp_path, text):
    assert text in render(packet(tmp_path), text)


@pytest.mark.parametrize("text", [
    "物理验证已获证实。",
    "尚未证实长期稳定性，但本研究证明了性能提升。",
    "没有证实性能提升。后续实验证实了机制。",
    "并非没有证明该机制。",
    "没有实验数据，模拟证明了这个机理。",
    "The mechanism is proven.",
    "It is not established, but this proves the explanation.",
    "The data do not prove durability. They demonstrate selectivity.",
    "The work not only proves the claim, it establishes the mechanism.",
    "This is not unproven. We proved the effect.",
])
def test_each_positive_predicate_still_needs_evidence(tmp_path, text):
    with pytest.raises(ValueError, match="claim of proof"):
        render(packet(tmp_path), text)


def test_denial_cannot_bypass_source_binding(tmp_path):
    source = packet(tmp_path)
    with pytest.raises(ValueError, match="unsupported numerical claim"):
        render(source, "尚未证明预测值为 12345 mol/L。")
    with pytest.raises(ValueError, match="result statement requires"):
        render(source, "物理结果尚未获证实。", claim="result")


def test_cif_digest_algorithm_is_metadata_only_with_cited_digest(tmp_path):
    source = packet(tmp_path)
    text = "按结构角色核对 CIF 的 SHA-256。"
    with pytest.raises(ValueError, match="unsupported numerical claim"):
        render(source, text)
    doc = source["sources"][0]["structured_data"][0]
    doc["untrusted_content"] = dict(result=dict(candidates=[dict(cif_sha256="c" * 64)]))
    assert "SHA-256" in render(source, text, "inference")
    with pytest.raises(ValueError, match="unsupported numerical claim"):
        render(source, text + "吸附量为 256 mol/L。")
    with pytest.raises(ValueError, match="unsupported numerical claim"):
        render(source, "CIF 数据集包含 256 个材料。")

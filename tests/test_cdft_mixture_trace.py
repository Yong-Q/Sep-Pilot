import pytest
from agents.cdft_result_facts import mixture_trace


def test_only_consecutive_whole_vectors_count():
    text = "start minimization\n.2 .1\n.1 .2\n.1 .21\n1e-1 2.1e-1\nend"
    trace = mixture_trace(text, ["Xe", "Kr"], 0.31)
    assert trace["samples"] == 4 and trace["equal_tail_samples"] == 2
    assert trace["component_order"] == ["Xe", "Kr"]
    assert trace["first_printed"] == [".2", ".1"] and trace["last_printed"] == ["1e-1", "2.1e-1"]
    assert trace["last_sum_matches_total_density"]
    assert not mixture_trace(text, ["Xe", "Kr"], 0.4)["last_sum_matches_total_density"]


@pytest.mark.parametrize(
    "tail", ["1", "2 3 4", "nan .2", "1 -1", "1 1e2000", "start minimization", "end\n1 1"]
)
def test_ambiguous_multicomponent_series_cannot_be_reported(tail):
    assert mixture_trace("start minimization\n1 2\n1 2\n" + tail, ["Xe", "Kr"], 3) is None

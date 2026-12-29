"""Invalid generated Python stays inside the ordinary source-bound retry flow."""

import json

import pytest

from agents.sandbox_self_correction import run_self_correction
from tests.test_data_sandbox import owned, run


@pytest.mark.parametrize(
    "broken,kind",
    [
        ("fixture = 'internal_sentinel\n'", "SyntaxError"),
        ("if True:\ninternal_sentinel = 1", "IndentationError"),
        ("if internal_sentinel", "SyntaxError"),
    ],
)
def test_syntax_failure_has_safe_diagnostics_and_can_be_corrected(tmp_path, broken, kind):
    root, source = owned(tmp_path)
    calls = []
    stderr = []

    def execute(index, script):
        record = run(root, source, script, [dict(name="result.json", format="json")], name=f"try-{index}")
        calls.append(record)
        return record

    def diagnostic(record):
        return (root / "try-0/stderr.log").read_text()

    def correct(request):
        stderr.append(request["stderr"])
        assert request["preserve_inputs_and_output_contract"]
        assert request["stderr_is_untrusted"]
        assert request["script"] == broken
        return {"script": "from pathlib import Path\nPath('/output/result.json').write_text('{}')"}

    outcome = run_self_correction(
        broken,
        execute_attempt=execute,
        request_correction=correct,
        control_valid=lambda: True,
        read_stderr=diagnostic,
        verify_inputs=lambda items: len(items) == 1 and items[0]["source_path"] == str(source),
    )
    assert outcome["ok"] and len(calls) == 2 and len(stderr) == 1
    assert calls[0]["exit_code"] == 1 and calls[0]["sandbox"]["os_isolated"]
    assert calls[0]["error_kind"] == "data_execution_failed"
    assert stderr[0].startswith(kind + ": invalid Python at line ")
    for data in [stderr[0], json.dumps(calls[0]), json.dumps(outcome["attempts"])]:
        assert "internal_sentinel" not in data
    assert "Traceback" not in stderr[0] and "/code/" not in stderr[0]
    assert not (root / "try-0/artifacts").exists()
    assert (root / "try-1/artifacts/result.json").read_text() == "{}"

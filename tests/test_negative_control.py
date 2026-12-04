"""Known-wrong controls must reach the verifier and fail an executed behavioral test."""

from pathlib import Path

import pytest

from tasksmith.gate import LocalSubprocessBackend


@pytest.mark.parametrize(
    ("agent", "report", "body", "verified"),
    [
        ("exit 7", "details.json", '{"total":1,"passed":0}', False),
        (":", "details.json", '{"total":1,"passed":1}', False),
        (":", "result.json", '{"statuses":{"test_a":"skipped","test_b":"error"}}', False),
        (
            ":",
            "junit.xml",
            '<testsuite tests="1" failures="0" errors="0"><testcase/></testsuite>',
            False,
        ),
        (
            ":",
            "stdout",
            "____ test_a ____\nE   ImportError: package\n____ test_b ____\nE   AssertionError\n2 failed",
            True,
        ),
        (":", "stdout", "1 failed\nModuleNotFoundError: example dependency", False),
        (":", "result.json", '{"statuses":{"test_a":"failed","test_b":"passed"}}', True),
        (":", "details.json", '{"total":2,"passed":1}', True),
    ],
)
def test_known_wrong_requires_a_behavioral_failure(
    tmp_path: Path, agent: str, report: str, body: str, verified: bool
) -> None:
    bundle = tmp_path / "bundle"
    for dirname in ("environment", "tests", "probes"):
        (bundle / dirname).mkdir(parents=True)
    (bundle / "task.toml").write_text("[environment]\n")
    probe = bundle / "probes/known_wrong.sh"
    probe.write_text(agent)
    evidence = f"cat <<'EVIDENCE'\n{body}\nEVIDENCE\n"
    if report != "stdout":
        evidence = f"cat > /logs/verifier/{report} <<'EVIDENCE'\n{body}\nEVIDENCE\n"
    (bundle / "tests/test.sh").write_text("echo 0 > /logs/verifier/reward.txt\n" + evidence)
    receipt = LocalSubprocessBackend().run_separate_verifier_trial(
        bundle,
        control_name="known_wrong_probe",
        agent_script_path=probe,
        expected_reward=0,
    )
    assert receipt.passed is verified
    assert receipt.behavioral_failure_verified is verified
    if agent == "exit 7":
        assert receipt.executed_tests == 0
        assert receipt.actual_reward is None

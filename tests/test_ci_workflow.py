"""The test workflow runs on every branch and pull request, and checks the web app's types and tests too."""

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "tests.yml"


def _triggers():
    """The lines of the workflow's top-level `on:` block (no YAML parser is a dependency)."""
    lines = WORKFLOW.read_text().splitlines()
    start = lines.index("on:")
    block = []
    for line in lines[start + 1:]:
        if line and not line.startswith(" "):
            break
        block.append(line.strip())
    return [line for line in block if line]


def test_runs_on_every_branch_and_pull_request():
    triggers = _triggers()
    assert "push:" in triggers and "pull_request:" in triggers
    assert not any(line.startswith(("branches", "paths")) for line in triggers), triggers


def test_runs_python_tests_web_tests_and_type_check():
    text = WORKFLOW.read_text()
    assert "run: pytest" in text
    assert "pip install -r requirements.lock" in text
    assert "run: npm test" in text
    assert "run: npx tsc --noEmit" in text

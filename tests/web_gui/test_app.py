# test_app.py
"""Tests for the Misfits web GUI."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web_gui.app import create_app  # noqa: E402
from src.web_gui.config import WebGUISettings  # noqa: E402


def _create_test_client() -> TestClient:
    settings = WebGUISettings(demo_mode=False)
    app = create_app(settings)
    return TestClient(app)


def test_index_page_returns_html() -> None:
    client = _create_test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert "Misfits Web GUI" in response.text


def test_state_endpoint_returns_payload() -> None:
    client = _create_test_client()

    response = client.get("/api/state")

    assert response.status_code == 200
    payload = response.json()
    assert "chaos_status" in payload
    assert "world_summary" in payload
    assert "characters" in payload


def test_chaos_endpoint_records_event() -> None:
    client = _create_test_client()

    response = client.post("/api/chaos")

    assert response.status_code == 200
    payload = response.json()
    assert payload["event"]


def _served_script() -> str:
    """Return the JavaScript exactly as the browser receives it."""

    client = _create_test_client()
    html = client.get("/").text
    start = html.index("<script>") + len("<script>")
    end = html.index("</script>", start)
    return html[start:end]


def test_template_is_a_raw_string_so_backslashes_survive() -> None:
    """Guard the bug where Python ate the backslashes in the JS.

    If HTML_TEMPLATE stops being a raw string, the served script contains
    ``class="muted"`` inside a double-quoted innerHTML assignment and the
    browser reports `Unexpected identifier 'muted'`.
    """

    script = _served_script()

    assert '\\"muted\\"' in script, "escaped quotes were stripped from the served JS"
    assert 'innerHTML = "<li class="muted">' not in script


def test_served_script_parses_as_javascript(tmp_path: Path) -> None:
    """Regression test: the served script block must be valid JavaScript.

    Parses with Node's ``--check`` so the failure mode (a syntax error that
    leaves the dashboard stuck on "Loading") is caught in CI rather than in a
    browser. Skips with a clear message when Node is unavailable.
    """

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed; cannot check served JavaScript")

    script_file = tmp_path / "served.js"
    script_file.write_text(_served_script(), encoding="utf-8")

    result = subprocess.run(
        [node, "--check", str(script_file)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, (
        "served JavaScript does not parse:\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )


def test_state_reports_demo_mode() -> None:
    """Demo mode must be reported so the GUI can show its banner."""

    settings = WebGUISettings(demo_mode=True)
    client = TestClient(create_app(settings))

    payload = client.get("/api/state").json()

    assert payload["mode"]["mode"] == "demo"
    assert payload["mode"]["label"]


def test_state_reports_mock_mode_when_demo_disabled() -> None:
    """With the demo generator off there is no LLM here: say 'mock', not 'live'."""

    client = _create_test_client()  # demo_mode=False

    payload = client.get("/api/state").json()

    assert payload["mode"]["mode"] == "mock"


def test_template_shows_mode_banner_and_surfaces_errors() -> None:
    """The page must carry a banner element and must not swallow errors."""

    html = _create_test_client().get("/").text

    assert 'id="mode-banner"' in html
    assert "applyMode" in html
    # Errors are rendered into the world status instead of leaving "Loading".
    assert "Error loading state:" in html

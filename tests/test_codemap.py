"""docs/CODEMAP.md names every module and script, and names nothing that does not exist.

The code map is how a reader, a person or an AI assistant, finds the file that
does a job. A map that misses a new module, or still names a deleted one,
sends them to the wrong place without saying so; these checks fail instead.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODEMAP = ROOT / "docs" / "CODEMAP.md"


def _named_paths() -> set[str]:
    text = CODEMAP.read_text(encoding="utf-8")
    return set(re.findall(r"`((?:src|scripts|tests|docs)/[^`\s]+\.(?:py|js|css|html|md))`", text))


def test_every_module_and_script_is_on_the_code_map():
    named = _named_paths()
    modules = {
        "src/" + path.relative_to(ROOT / "src").as_posix()
        for path in (ROOT / "src").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    scripts = {path.relative_to(ROOT).as_posix() for path in (ROOT / "scripts").glob("*.py")}
    missing = sorted((modules | scripts) - named)
    assert not missing, f"Add these to docs/CODEMAP.md: {missing}"


def test_every_path_on_the_code_map_exists():
    gone = sorted(path for path in _named_paths() if not (ROOT / path).is_file())
    assert not gone, f"docs/CODEMAP.md names files that do not exist: {gone}"

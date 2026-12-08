"""Finds the project folder and the data, report and figure folders inside it, and measures a path against Windows' limit.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

__all__ = [
    "WINDOWS_FILE_LIMIT",
    "WINDOWS_FOLDER_LIMIT",
    "ensure_dir",
    "figures_dir",
    "log_entry_files",
    "processed_data_dir",
    "project_root",
    "raw_data_dir",
    "reports_dir",
    "windows_long_paths",
    "windows_path_trouble",
]

# A marker file that exists only in the project root directory.
_ROOT_MARKER = "pyproject.toml"

# The longest folder and file paths Windows accepts unless long paths are on.
WINDOWS_FOLDER_LIMIT = 247
WINDOWS_FILE_LIMIT = 259


def project_root(start: Path | None = None) -> Path:
    """Return the full path of the folder that holds pyproject.toml."""
    here = (start or Path(__file__)).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate the project root: no '{_ROOT_MARKER}' found in "
        f"'{here}' or any of its parent directories."
    )


def log_entry_files(root: Path | None = None) -> list[Path]:
    """Every docs/assumptions/A-NN.md in number order, then every docs/findings/F-NN.md."""
    root = root or project_root()
    found: list[Path] = []
    for folder, letter in (("assumptions", "A"), ("findings", "F")):
        named = re.compile(rf"{letter}-\d{{2}}\.md")
        files = [f for f in (root / "docs" / folder).glob(f"{letter}-*.md") if named.fullmatch(f.name)]
        found += sorted(files, key=lambda f: int(f.stem[2:]))
    return found


def ensure_dir(path: Path) -> Path:
    """Create a directory (and any missing parents) and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_data_dir() -> Path:
    """Directory holding the original C-MAPSS text files. Treat as read-only."""
    return project_root() / "data" / "raw"


def processed_data_dir() -> Path:
    """Directory holding arrays produced by the preprocessing pipeline."""
    return ensure_dir(project_root() / "data" / "processed")


def reports_dir() -> Path:
    """Directory for generated tables, logs and summaries."""
    return ensure_dir(project_root() / "reports")


def figures_dir() -> Path:
    """Directory for generated figures."""
    return ensure_dir(project_root() / "reports" / "figures")


def windows_long_paths() -> bool:
    """Whether this computer accepts paths past Windows' limit; always True off Windows."""
    if os.name != "nt":
        return True
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def windows_path_trouble(folder: Path, longest_file: str, *, limited: bool | None = None) -> str | None:
    """Why Windows would refuse to make the folder or write the file into it, or None if it would not."""
    if limited is None:
        limited = not windows_long_paths()
    folder_length = len(str(folder))
    file_length = folder_length + 1 + len(longest_file)
    if not limited or (folder_length <= WINDOWS_FOLDER_LIMIT and file_length <= WINDOWS_FILE_LIMIT):
        return None
    return (
        f"Windows would refuse to write into {folder}: the folder's path is {folder_length} characters "
        f"long and its files' paths {file_length}, where Windows accepts at most "
        f"{WINDOWS_FOLDER_LIMIT} for a folder and {WINDOWS_FILE_LIMIT} for a file unless long paths are "
        "switched on. Switch them on (the group policy 'Enable Win32 long paths', or the registry value "
        "LongPathsEnabled set to 1), or move the project to a shorter folder."
    )

"""An explanation's folder is measured against Windows' path limit before anything is computed.

On 2026-12-08 two explanations of a DS07 run failed on Windows: the run's own
folder name is 120 characters long, and the explanation's folder inside it
reached 248 characters (walks, refused when made) and 247 (SHAP, made, but its
first file then reached 262 and was refused, after 94 s of computing).
"""

from __future__ import annotations

import importlib.util
import re
from argparse import Namespace
from pathlib import Path, PureWindowsPath

from thesis_gnn_rul_xai.utils.paths import (
    WINDOWS_FILE_LIMIT,
    WINDOWS_FOLDER_LIMIT,
    windows_long_paths,
    windows_path_trouble,
)

ROOT = Path(__file__).resolve().parents[1]
DS07_RUN = PureWindowsPath(
    r"D:\Main\University\Thesis\Code\Thesis GNN RUL XAI\reports"
    r"\ds07_ncmapss_complete_row_minmax_global_uncap_5seed_varsplit_lstm32_train37e860_cfg59b425"
    r"_07af390-dirty_20261208T134343Z"
)


def _explain_script():
    spec = importlib.util.spec_from_file_location("explain_script", ROOT / "scripts" / "explain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_two_failures_of_2026_12_08_are_the_ones_the_check_refuses():
    """The folder that could not be made, and the file that could not be written, are both refused; one character less is not."""
    walks = DS07_RUN / "explanations" / "walks_engine_unit5_seed46_07af390-dirty_20261208T135408Z"
    shap = DS07_RUN / "explanations" / "shap_engine_unit5_seed46_07af390-dirty_20261208T135250Z"
    assert len(str(walks)) == WINDOWS_FOLDER_LIMIT + 1
    assert len(str(shap)) == WINDOWS_FOLDER_LIMIT
    assert len(str(shap / "code_state.zip")) == WINDOWS_FILE_LIMIT + 3
    for refused in (walks, shap):
        trouble = windows_path_trouble(refused, "code_state.zip", limited=True)
        assert trouble is not None and "LongPathsEnabled" in trouble and "shorter folder" in trouble
    # At both limits exactly Windows accepts the path, and one character more it does not:
    # the 247-character folder leaves 11 characters for a file name.
    assert windows_path_trouble(shap, "x" * 11, limited=True) is None
    assert windows_path_trouble(shap, "x" * 12, limited=True) is not None


def test_an_explanation_of_that_run_is_now_named_to_fit():
    """The engine stands for the scope and the commit is left to summary.json, so the same explanation now fits."""
    explain = _explain_script()
    arguments = Namespace(method="walks", scope="engine", every=1, gamma=None)
    folder = explain._output_folder(arguments, DS07_RUN, 5, 46)
    assert re.fullmatch(r"walks_unit5_seed46_\d{8}T\d{6}Z", folder.name)
    assert folder.parent == DS07_RUN / "explanations"
    assert windows_path_trouble(folder, explain.LONGEST_FILE, limited=True) is None
    # Every test engine at once keeps its scope's name in place of an engine.
    everyone = explain._output_folder(Namespace(method="shap", scope="test", every=2, gamma=None), DS07_RUN, None, 47)
    assert re.fullmatch(r"shap_test_every2_seed47_\d{8}T\d{6}Z", everyone.name)


def test_the_longest_file_the_script_measures_with_is_the_longest_it_writes():
    """Every file an explanation's folder receives is named in the script or the code archive, and none is longer."""
    explain = _explain_script()
    written = re.findall(r'output / "([^"]+)"', (ROOT / "scripts" / "explain.py").read_text(encoding="utf-8"))
    archive = re.findall(r'Path\(directory\) / "([^"]+)"',
                         (ROOT / "src/thesis_gnn_rul_xai/utils/provenance.py").read_text(encoding="utf-8"))
    names = set(written) | set(archive)
    assert {"values.csv", "summary.json", "top_walks.csv", "flipping.csv", "code_state.zip"} <= names
    assert max(len(name) for name in names) == len(explain.LONGEST_FILE)


def test_off_windows_or_with_long_paths_on_nothing_is_refused():
    """Without the limit, a path of any length passes; off Windows the limit never applies."""
    deep = DS07_RUN / ("x" * 200)
    assert windows_path_trouble(deep, "code_state.zip", limited=False) is None
    assert windows_path_trouble(deep, "code_state.zip", limited=True) is not None
    if not windows_long_paths():
        return
    assert windows_path_trouble(deep, "code_state.zip") is None

"""Tests for the documentation website: it must never invent, leak or drift."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from thesis_gnn_rul_xai.docsite import catalog, figures, markup, playground, results
from thesis_gnn_rul_xai.utils.paths import project_root


@pytest.fixture(scope="module")
def root() -> Path:
    return project_root()


@pytest.fixture(scope="module")
def site_catalog(root: Path) -> catalog.Catalog:
    return catalog.build_catalog(root)


@pytest.fixture()
def stored_runs(root: Path) -> list[dict]:
    """Every training run in reports/, as the playground lists them, or skip if there are none.

    `reports/*` is deliberately not committed -- a run directory is written per
    training run and they accumulate -- so a fresh clone has none, and neither
    does the CI runner. Tests about stored runs therefore skip there for the
    same reason the data-dependent tests do: the artefact is absent, not wrong.
    """
    runs = playground.list_runs(root)
    if not runs:
        pytest.skip(
            f"No training runs are stored in {root / 'reports'}. They are not "
            "committed (see .gitignore), so a fresh clone has none. Produce "
            "one with `python scripts/train.py --seeds 5`."
        )
    return runs


# -- the markup renderer ---------------------------------------------------


def test_headings_get_the_anchor_github_would_give_them():
    rendered = markup.render_markdown("## 8. Results so far\n")
    assert rendered.headings[0].anchor == "8-results-so-far"
    assert 'id="8-results-so-far"' in rendered.html


def test_two_headings_with_the_same_words_get_different_anchors():
    rendered = markup.render_markdown("## Files\ntext\n## Files\nmore\n")
    assert [h.anchor for h in rendered.headings] == ["files", "files-1"]


@pytest.mark.parametrize("filename,process_count", [
    ("01_the_problem.md", 5), ("04_the_pipeline.md", 8),
    ("09_temporal.md", 13), ("02_graphs.md", 2), ("05_the_model.md", 7),
    ("03_explainability.md", 2),
    ("10_dynamic_shap.md", 5), ("11_gnn_lrp.md", 4),
])
def test_tutorials_separate_concepts_examples_and_results(root: Path, filename, process_count):
    """Every process has named phases and keeps its optional code before the output."""
    import re

    path = "docs/learn/" + filename
    source = (root / path).read_text(encoding="utf-8")
    rendered = markup.render_markdown(source, source_path=path)
    processes = [i for i, h in enumerate(rendered.headings) if h.text == "Process"]
    assert len(processes) == process_count
    for i in processes:
        phases = rendered.headings[i + 1:i + 4]
        assert [h.text for h in phases] == ["Input", "Function", "Output"]
        assert all(h.level == rendered.headings[i].level + 1 for h in phases)
        function_html = rendered.html.split(f'id="{phases[1].anchor}"', 1)[1]
        function_html = function_html.split(f'id="{phases[2].anchor}"', 1)[0]
        assert '<summary>Example in Python</summary>' in function_html
        assert '<div class="code-block">' in function_html
        example_html = function_html.split('<details class="process-example">', 1)[1]
        assert '<div class="code-block">' in example_html.split('</details>', 1)[0]
        assert '</details>' in function_html
    concepts = re.sub(r'<details\b[\s\S]*?</details>', '', source)
    for implementation_name in (
        "DataFrame", "NumPy", "read_cmapss_frame", "attach_rul", "PAPER_SENSOR_COLUMNS",
        "apply_piecewise_rul", "apply_ewma", "split_units_by_id", "OperatingConditionEncoder",
        "SensorNormalizer", "make_windows", "make_last_windows", "subset_by_units", "WindowedDataset",
    ):
        assert implementation_name not in concepts, implementation_name
    for heading in rendered.headings:
        match = re.fullmatch(r"(\d+) — (.+)", heading.text)
        if match:
            assert f'id="{heading.anchor}" class="tutorial-stage"' in rendered.html
            assert f'<span class="stage-number">{match[1]}</span>' in rendered.html
    steps = [int(h.text.split(" — ")[0]) for h in rendered.headings if re.match(r"\d+ — ", h.text)]
    assert steps == list(range(1, len(steps) + 1))
    assert rendered.html.index('class="algorithm-intro"') < rendered.html.index('class="tutorial-stage"')


@pytest.mark.parametrize("filename", [
    "01_the_problem.md", "04_the_pipeline.md", "09_temporal.md", "02_graphs.md", "05_the_model.md",
    "03_explainability.md", "10_dynamic_shap.md", "11_gnn_lrp.md",
])
def test_tutorial_contents_show_sections_without_process_phases(root: Path, filename):
    """Both contents menus retain section links and leave the process detail in the article."""
    import re
    import shutil
    import subprocess
    from dataclasses import asdict

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to check the contents menu.")
    path = "docs/learn/" + filename
    headings = markup.render_markdown((root / path).read_text(encoding="utf-8"), source_path=path).headings
    source = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    function = re.search(r"  function buildToc\(headings\) \{[\s\S]*?\n  \}", source)[0]
    script = r"""
const vm = require('vm'), fs = require('fs'), assert = require('node:assert/strict');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const el = (tag, attrs) => ({tag, attrs, children: [], appendChild(child) {this.children.push(child);}});
const panel = el('aside', {});
let folded;
const title = {parentNode: {insertBefore(node) {folded = node;}}};
const context = {tocPanel: panel, content: {querySelector: selector => selector === '.toc-inline' ? null : title},
  el, pageRoute: () => '#/doc/docs/learn/01_the_problem.md', spyOnScroll: () => {}, escapeHtml: text => text};
vm.createContext(context); vm.runInContext(payload.function, context);
context.buildToc(payload.headings);
for (const target of [panel, folded]) {
  const links = target.children.filter(x => x.tag === 'a');
  const sections = payload.headings.filter(h => h.level >= 2 && h.level <= 3 && h.text !== 'Process');
  assert.equal(links.length, sections.length);
  assert.ok(!links.some(x => /^(Process|Input|Function|Output)$/.test(x.attrs.text)));
  for (const heading of sections) {
    const link = links.find(x => x.attrs['data-anchor'] === heading.anchor);
    assert.ok(link, heading.text);
    assert.equal(link.attrs.href, '#/doc/docs/learn/01_the_problem.md#' + heading.anchor);
    if (/^\d+ — /.test(heading.text)) {
      assert.equal(link.attrs.text, heading.text.replace(' — ', '. '));
      assert.ok(!link.attrs.html);
    }
  }
}
"""
    result = subprocess.run([node, "-e", script], cwd=root, capture_output=True, text=True,
                            input=json.dumps({"function": function, "headings": [asdict(h) for h in headings]}))
    assert result.returncode == 0, result.stderr


def test_mathematics_survives_the_markdown_parser_untouched():
    # An underscore inside a formula is a subscript, not the start of italics.
    rendered = markup.render_markdown(r"Then $\mathrm{RUL}_{\max} = 125$ holds.")
    assert r"\mathrm{RUL}_{\max} = 125" in rendered.html
    assert "<em>" not in rendered.html
    assert rendered.has_math


def test_a_dollar_sign_inside_code_is_not_treated_as_mathematics():
    rendered = markup.render_markdown("Run `echo $HOME` and `echo $PATH` now.")
    assert not rendered.has_math
    assert "math-inline" not in rendered.html


def test_display_mathematics_is_marked_up_as_display():
    rendered = markup.render_markdown("$$a = b$$")
    assert "math-display" in rendered.html


@pytest.mark.parametrize("page", sorted(project_root().glob("docs/learn/*.md"))
                         + sorted(project_root().glob("docs/resources/*.md")), ids=lambda p: p.name)
def test_no_formula_on_a_taught_page_is_left_as_raw_dollar_signs(page: Path):
    # An inline formula split across two lines is not typeset; 19 were, on three of these pages, until 2026-10-19.
    html = markup.render_markdown(page.read_text(encoding="utf-8")).html
    html = re.sub(r"<code>[\s\S]*?</code>|<span class=\"math-(?:inline|display)\">[\s\S]*?</span>", "", html)
    shown = re.sub(r"<[^>]+>", "", html)
    assert "$" not in shown, shown[max(0, shown.find("$") - 80):shown.find("$") + 80]


def test_links_between_documents_are_rewritten_to_site_addresses():
    rendered = markup.render_markdown(
        "See [the entry](../../../docs/assumptions/A-01.md#a-01) and [up](../README.md).",
        source_path="src/thesis_gnn_rul_xai/data/README.md",
    )
    assert "#/doc/docs/assumptions/A-01.md#a-01" in rendered.html
    assert "#/doc/src/thesis_gnn_rul_xai/README.md" in rendered.html


def test_an_external_link_is_left_alone():
    rendered = markup.render_markdown("[NASA](https://www.nasa.gov/)")
    assert 'href="https://www.nasa.gov/"' in rendered.html


def test_a_picture_in_a_document_is_shown_through_the_image_route():
    rendered = markup.render_markdown(
        "![The engine](images/arias_chao_2021_figure2_engine_schematic.png)",
        source_path="docs/resources/ncmapss.md",
    )
    assert (
        'src="/api/image?path=docs/resources/images/arias_chao_2021_figure2_engine_schematic.png"'
        in rendered.html
    )
    # A picture on the web is left where it is.
    outside = markup.render_markdown("![x](https://example.org/a.png)")
    assert 'src="https://example.org/a.png"' in outside.html


def test_the_image_route_serves_only_pictures_from_the_docs_folder(live_site: str, root: Path):
    import urllib.error
    import urllib.request

    def fetch(path: str) -> tuple[int, str, bytes]:
        try:
            with urllib.request.urlopen(f"{live_site}/api/image?path={path}", timeout=60) as response:
                return response.status, response.headers["Content-Type"], response.read()
        except urllib.error.HTTPError as refused:
            return refused.code, refused.headers["Content-Type"], refused.read()

    picture = "docs/resources/images/arias_chao_2021_figure2_engine_schematic.png"
    status, kind, body = fetch(picture)
    assert status == 200 and kind == "image/png"
    assert body == (root / picture).read_bytes()
    # Not a picture, outside docs/, or not there: refused.
    for path in ("README.md", "docs/resources/ncmapss.md", "../outside.png",
                 "docs/resources/images/not_there.png"):
        assert fetch(path)[0] == 404, path


def test_a_link_to_a_paper_opens_its_pdf_at_the_cited_page_in_a_new_tab():
    rendered = markup.render_markdown(
        "[Kipf and Welling](../references/kipf_2017_graph_convolutional_networks.pdf#page=3)",
        source_path="docs/resources/gcn.md",
    )
    assert (
        'href="/api/paper?path=docs/references/kipf_2017_graph_convolutional_networks.pdf#page=3"'
        in rendered.html
    )
    assert 'target="_blank" rel="noopener"' in rendered.html


def test_an_identifier_in_prose_becomes_a_link_to_its_entry():
    rendered = markup.render_markdown("This follows A-07, unlike F-11.")
    assert 'href="#/entry/A-07"' in rendered.html
    assert 'href="#/entry/F-11"' in rendered.html


def test_an_identifier_inside_code_is_left_alone():
    rendered = markup.render_markdown("The comment reads `ASSUMPTION A-07` there.")
    assert 'href="#/entry/A-07"' not in rendered.html


def test_a_page_heading_can_show_the_menu_name_and_keep_its_anchor():
    rendered = markup.render_markdown(
        "# windowing — cut each engine's history\n\ntext\n\n# A second title\n"
    )
    named = markup.name_first_heading(rendered.html, "Cutting windows")
    # The words change; the anchor a GitHub link was written against does not.
    assert '<h1 id="windowing--cut-each-engines-history">Cutting windows<a class="anchor"' in named
    assert '<h1 id="a-second-title">A second title<a class="anchor"' in named


def test_a_whole_source_file_does_not_name_its_language_twice():
    assert "code-language" not in markup.code_block("x = 1\n", "python", label=False)
    assert "code-language" in markup.code_block("x = 1\n", "python")
    assert "code-language" in markup.render_markdown("```python\nx = 1\n```\n").html


def test_the_code_panels_the_colours_are_chosen_against_are_the_stylesheets(root: Path):
    import re

    css = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.css").read_text(encoding="utf-8")
    blocks = {
        "light": re.search(r":root \{(.*?)\}", css, re.DOTALL).group(1),
        "dark": re.search(r'html\[data-theme="dark"\] \{(.*?)\}', css, re.DOTALL).group(1),
    }
    for theme, block in blocks.items():
        for name, colour in markup.CODE_PANELS[theme].items():
            assert re.search(rf"--{name}: {colour};", block), (theme, name)


def test_every_code_colour_reads_on_its_own_panel_in_both_themes():
    """CLAUDE.md rule 11 asks for 4.5 to 1. The light scheme's colours once
    showed through on the dark panel, where blue measured 2.01 to 1, and a
    light background behind every line of dark-theme code made it unreadable."""
    import re

    sheet = markup.pygments_stylesheet()
    rules = sheet.strip().splitlines()
    assert rules
    for rule in rules:
        theme = "dark" if rule.startswith('html[data-theme="dark"]') else "light"
        prefix = 'html[data-theme="dark"] ' if theme == "dark" else ""
        selectors = rule.split(" {")[0].split(", ")
        # Only code is coloured: a document's code blocks and a notebook's code cells.
        assert [s.rsplit(" .", 1)[0] for s in selectors] == [
            f"{prefix}.code-block pre code",
            f"{prefix}.notebook-frame .highlight pre",
        ], rule
        assert "background" not in rule, rule
        for colour in re.findall(r"color: (#[0-9a-f]{6})", rule):
            ratio = markup.contrast_ratio(colour, markup.CODE_PANELS[theme]["panel"])
            assert ratio >= 4.5, (rule, round(ratio, 2))


def test_every_document_in_the_repository_renders():
    for path in sorted(project_root().glob("docs/**/*.md")):
        relative = path.relative_to(project_root()).as_posix()
        rendered = markup.render_markdown(
            path.read_text(encoding="utf-8"), source_path=relative
        )
        assert rendered.html, f"{relative} rendered to nothing"


# -- the catalog -----------------------------------------------------------


def test_the_catalog_finds_the_taught_pages(site_catalog: catalog.Catalog):
    learn = next(s for s in site_catalog.sections if s.key == "learn")
    taught = [doc for doc in learn.documents if doc.kind == "learn"]
    assert [(doc.title, doc.depth) for doc in taught] == [
        ("Start here", 0), ("Data", 0), ("Preprocessing", 0),
        ("Temporal algorithm", 0), ("GNN", 0), ("Architecture and training", 1),
        ("XAI", 0), ("Dynamic SHAP", 1), ("GNN-LRP", 1),
        ("Follow one real example", 0), ("Reading a result", 0),
        ("Paper, choice or measurement", 0),
    ]
    assert all(doc.words > 200 for doc in taught)


def test_the_catalog_finds_one_readme_for_every_source_folder(
    site_catalog: catalog.Catalog, root: Path
):
    folders = {
        path.parent.name
        for path in (root / "src" / "thesis_gnn_rul_xai").glob("*/README.md")
    }
    listed = {
        doc.path.split("/")[-2]
        for doc in site_catalog.by_path.values()
        if doc.path.startswith("src/") and doc.path.count("/") == 3
    }
    assert folders == listed


def test_the_catalog_lists_every_per_file_page_under_data(
    site_catalog: catalog.Catalog, root: Path
):
    """Each file under data/ keeps its own page beside its code, and the
    website's menu is written by hand, so a new page can be added to the folder
    and forgotten here. This compares the two."""
    on_disk = {
        path.parent.name
        for path in (root / "src" / "thesis_gnn_rul_xai" / "data").glob("*/README.md")
    }
    listed = {
        doc.path.split("/")[-2]
        for doc in site_catalog.by_path.values()
        if doc.path.startswith("src/thesis_gnn_rul_xai/data/")
        and doc.path.count("/") == 4
    }
    assert on_disk == listed


def test_the_menu_has_the_playground_and_five_sections(site_catalog: catalog.Catalog):
    assert site_catalog.primary is not None
    assert site_catalog.primary.path == "explore/playground"
    assert [section.title for section in site_catalog.sections] == [
        "Learn the method",
        "Notebooks",
        "Code",
        "Choices and checks",
        "Resources",
    ]
    # The reading list is listed once, at the end of the section that explains the papers.
    resources = next(s for s in site_catalog.sections if s.key == "resources")
    assert resources.documents[-1].path == "docs/REFERENCES.md"
    assert [doc.path for doc in site_catalog.by_path.values()].count("docs/REFERENCES.md") == 1
    # The playground is the one page drawn here rather than read from a file.
    explore = [doc.path for doc in site_catalog.by_path.values() if doc.kind == "explore"]
    assert explore == ["explore/playground"]


def test_pages_that_repeat_other_pages_are_not_in_the_menu(
    site_catalog: catalog.Catalog, root: Path
):
    listed = set(site_catalog.by_path)
    # The files stay in the repository; only the menu leaves them out.
    for path in ("README.md", "docs/audits/AUDIT_2026-08-31_paper_against_code.md"):
        assert (root / path).is_file(), path
        assert path not in listed, path
    code = next(s for s in site_catalog.sections if s.key == "code")
    assert ("data/raw/README.md", "Getting the NASA data") in {
        (doc.path, doc.title) for doc in code.documents
    }
    checks = next(s for s in site_catalog.sections if s.key == "checks")
    assert [doc.title for doc in checks.documents[:2]] == ["Assumptions", "Findings"]
    # Each entry is a page of its own, opened from its folder's table, not from the menu.
    assert "docs/assumptions/A-07.md" not in listed


def test_every_listed_page_has_a_first_heading_to_show_its_menu_name(
    site_catalog: catalog.Catalog, root: Path
):
    for doc in site_catalog.by_path.values():
        if not doc.path.endswith(".md"):
            continue
        rendered = markup.render_markdown(
            catalog.read_document(doc.path, root), source_path=doc.path
        )
        assert any(heading.level == 1 for heading in rendered.headings), doc.path


def test_reading_a_file_outside_the_project_is_refused(root: Path):
    with pytest.raises(ValueError, match="outside the project"):
        catalog.read_document("../../../etc/passwd", root)


def test_search_finds_a_phrase_that_is_certainly_there(
    site_catalog: catalog.Catalog, root: Path
):
    hits = catalog.search("piecewise", site_catalog, root)
    assert hits
    assert all(set(hit) == {"path", "title", "context"} for hit in hits)


def test_search_reads_the_assumptions_and_findings_though_they_are_not_in_the_menu(
    site_catalog: catalog.Catalog, root: Path
):
    hits = catalog.search("Glorot uniform", site_catalog, root)
    entry = [hit for hit in hits if hit["path"] == "docs/assumptions/A-14.md"]
    assert entry, "the entry on the starting weights was not searched"
    assert entry[0]["title"].startswith("A-14 — ")


def test_search_ignores_a_query_too_short_to_mean_anything(
    site_catalog: catalog.Catalog, root: Path
):
    assert catalog.search("a", site_catalog, root) == []


# -- the assumptions log and the stored runs -------------------------------


def test_every_assumption_and_finding_is_picked_up(root: Path):
    entries = results.load_entries(root)
    identifiers = [entry.identifier for entry in entries]

    assert len(identifiers) == len(set(identifiers)), "an entry was listed twice"
    assumptions = sorted(i for i in identifiers if i.startswith("A-"))
    findings = sorted(i for i in identifiers if i.startswith("F-"))

    # The log numbers its entries consecutively from 01, so a gap means the
    # parser missed one rather than that the log skipped a number.
    assert assumptions == [f"A-{n:02d}" for n in range(1, len(assumptions) + 1)]
    assert findings == [f"F-{n:02d}" for n in range(1, len(findings) + 1)]


def test_each_entry_opens_as_a_page_under_its_own_heading(root: Path):
    for entry in results.load_entries(root):
        rendered = markup.render_markdown(
            catalog.read_document(entry.path, root), source_path=entry.path
        )
        first = rendered.headings[0]
        assert first.level == 1, f"{entry.identifier} does not open with its own heading"
        assert first.text.startswith(f"{entry.identifier} — "), entry.path


def test_a_withdrawn_entry_is_not_reported_as_active(root: Path):
    entries = {entry.identifier: entry for entry in results.load_entries(root)}
    assert entries["A-08"].status == "withdrawn"


def test_an_entry_superseded_in_its_body_is_picked_up(tmp_path: Path):
    """A status can sit in an entry's body rather than its title, and must count.

    A-06 and A-18 used that form while A-22 had removed the validation split.
    Both became active again on 2026-09-09, when the log caught up with the
    split's return on 2026-09-08 (this said 2026-09-02 until corrected on
    2026-10-02, see A-06), so no entry in the log exercises the
    branch any more, and it is checked here against a log written in the test
    rather than left uncovered until some future entry needs it.
    """
    entry = tmp_path / "docs" / "assumptions" / "A-99.md"
    entry.parent.mkdir(parents=True)
    entry.write_text(
        "# A-99 — A title carrying no status word\n\n"
        "**Superseded 2026-08-29 by A-22.** The reproduction holds nothing "
        "out.\n",
        encoding="utf-8",
    )
    entries = {entry.identifier: entry for entry in results.load_entries(tmp_path)}
    assert entries["A-99"].status == "superseded"


def test_a_status_word_in_ordinary_prose_does_not_retire_an_entry(root: Path):
    # A-25's title says the order "reverses" the paper's Fig. 1, and an earlier
    # version of the parser read that as the entry having been reversed.
    entries = {entry.identifier: entry for entry in results.load_entries(root)}
    assert entries["A-25"].status == "active"
    assert "reverses" in entries["A-25"].title


def test_only_the_entries_that_say_so_are_retired(root: Path):
    retired = {
        entry.identifier
        for entry in results.load_entries(root)
        if entry.status != "active"
    }
    # A-06 and A-18 were here until 2026-09-09, when the log caught up with
    # the validation split's return on 2026-09-08 and both entries became
    # active again (this said 2026-09-02 until corrected 2026-10-02).
    assert retired == {"A-08"}


def test_every_stored_run_names_the_commit_that_produced_it(stored_runs):
    for run in stored_runs:
        assert run["commit"] and run["commit"] != "unknown", run["name"]
        assert run["dirty"] == run["commit"].endswith("-dirty")


def test_a_single_seed_run_keeps_its_missing_spread_as_missing(stored_runs):
    for run in stored_runs:
        if run["seeds"] == 1:
            assert (run["std"] or {}).get("rmse") is None
            return
    pytest.skip("no single-seed run is stored")


# The sensitivity study started on 2026-09-30 trained its scenarios from
# changing states of the code, so 20 of its 54 runs record a later commit than
# the folder's name. Until they are redone from one commit, the open item on that
# study in docs/PENDING.md, this folder alone is let through, which weakens the
# check; the test fails once the folder no longer needs it.
MIXED_COMMIT_STUDY = "sensitivity_fd65a3b-dirty_20260930T160040Z/"


def test_the_directory_name_of_every_run_carries_its_commit(stored_runs):
    let_through = [run["name"] for run in stored_runs
                   if run["name"].startswith(MIXED_COMMIT_STUDY) and run["commit"] not in run["name"]]
    for run in stored_runs:
        assert run["commit"] in run["name"] or run["name"] in let_through, run["name"]
    if any(run["name"].startswith(MIXED_COMMIT_STUDY) for run in stored_runs):
        assert let_through, f"Every run in {MIXED_COMMIT_STUDY} now carries its commit: remove the exemption."


def test_a_verification_report_is_not_listed_as_a_training_run(stored_runs):
    # scripts/verify_claims.py writes into reports/ too, with no scores in it.
    # Listing one as a run would show a row of dashes that reads like a
    # training run that failed.
    directories = {run["name"] for run in stored_runs}
    assert not any(name.startswith("verification_") for name in directories)


def test_every_listed_run_has_the_four_measures(stored_runs):
    for run in stored_runs:
        assert set(run["mean"]) >= {"rmse", "score", "r2", "asue"}, run["name"]
        assert run["mean"]["rmse"] is not None, run["name"]


def test_the_latest_verification_is_found_and_says_what_it_checked(root: Path):
    checked = results.latest_verification(root)
    if checked is None:
        pytest.skip("scripts/verify_claims.py has not been run here")
    assert checked.checked > 0
    assert checked.directory.startswith("verification_")
    assert checked.commit in checked.directory


# -- the figures -----------------------------------------------------------


def test_every_figure_is_listed_exactly_once():
    names = figures.figure_names()
    assert len(names) == len(set(names))


def test_the_figures_that_need_nothing_all_draw():
    for figure in figures.FIGURES:
        if figure.needs_data or figure.needs_torch:
            continue
        drawn = figures.render_figure(figure.name)
        assert drawn.startswith("<svg"), figure.name
        assert "figure-notice" not in drawn, figure.name


def test_an_unknown_figure_says_so_instead_of_failing():
    drawn = figures.render_figure("no-such-figure")
    assert "figure-notice" in drawn
    assert "no such figure" in drawn.lower()


def test_a_figure_needing_the_nasa_files_says_so_when_they_are_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(figures, "raw_data_dir", lambda: tmp_path)
    drawn = figures.render_figure("rul-curve")
    assert "figure-notice--data" in drawn
    assert "nasa" in drawn.lower()
    # It must point at the download rather than draw something invented.
    assert "<svg" not in drawn


def test_the_correlation_figure_is_the_papers_eighteen_by_eighteen_table(raw_dir: Path):
    """The paper's Fig. 5 has eighteen rows: engine, cycle, two settings, fourteen sensors."""
    import numpy as np

    from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS

    labels, matrix = figures.correlation_table()
    assert len(labels) == 18
    assert matrix.shape == (18, 18)
    assert labels[:2] == ["unit", "cycle"]
    assert labels[-14:] == list(PAPER_SENSOR_SYMBOLS)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix, matrix.T)
    drawn = figures.render_figure("correlation")
    assert drawn.startswith("<svg")
    assert "figure-notice" not in drawn
    for label in labels:
        assert label in drawn


def test_the_cmapss_page_charts_show_every_engine_sensor_and_pair(raw_dir: Path):
    """One dot per training engine, one panel and one bar per sensor, and every pair once in each chart of pairs."""
    import itertools
    import re

    from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS

    lives = re.findall(r"<title>Engine (\d+): failed after (\d+) cycles</title>",
                       figures.render_figure("lifetimes"))
    assert sorted(int(engine) for engine, _ in lives) == list(range(1, 101))
    assert dict(lives)["39"] == "128" and dict(lives)["69"] == "362"
    trends = figures.render_figure("sensor-trends")
    for symbol in PAPER_SENSOR_SYMBOLS:
        assert f"<title>{symbol}: the median of the 100 engines" in trends, symbol
    pairs = {f"{first} and {second}" for first, second in itertools.combinations(PAPER_SENSOR_SYMBOLS, 2)}
    tiles = dict(re.findall(r"<title>(\w+ and \w+), readings: (-?\d\.\d{3})</title>",
                            figures.render_figure("sensor-correlations")))
    assert set(tiles) == pairs
    assert (tiles["T50 and Ps30"], tiles["Ps30 and phi"]) == ("0.830", "-0.847")
    # Readings beside their changes: the example pair as two clouds, and all 91 pairs under each.
    changes = figures.render_figure("sensor-changes")
    for what, points, value, largest in (("readings", "20,631", "0.830", 0.847), ("changes", "20,531", "0.010", 0.048)):
        assert f"<title>T50 against Ps30, {what}: {points} points, correlation {value}</title>" in changes
        marks = re.findall(rf"<title>(\w+ and \w+), {what}: (-?\d\.\d{{3}})</title>", changes)
        assert len(marks) == 91 and {pair for pair, _ in marks} == pairs
        assert max(abs(float(size)) for _, size in marks) == largest
    # The key stands once, under the title, and no word inside a frame stands on a counted square.
    assert changes.count("stronger colour: more flights") == changes.count("the straight line that fits best") == 1
    squares = [(float(x), float(y), float(x) + float(side), float(y) + float(side))
               for x, y, side in re.findall(r"M([\d.]+) ([\d.]+)h([\d.]+)v", changes)]
    inside = re.findall(r'<text x="([\d.]+)" y="([\d.]+)" text-anchor="start" font-size="(\d+)"[^>]*'
                        r'paint-order="stroke">([^<]*)</text>', changes)
    assert [words for *_, words in inside] == [
        "correlation +0.83", "high together, low together", "correlation +0.01", "no pattern"]
    assert len(squares) == 1175
    for x, y, size, words in inside:
        # Half the letters' height for each character is wider than Chromium draws these words
        # (0.48 of it), and 1.5 more on every side is the outline round the letters.
        left, top = float(x) - 1.5, float(y) - float(size) - 1.5
        right, bottom = float(x) + 0.5 * float(size) * len(words) + 1.5, float(y) + 0.25 * float(size) + 1.5
        assert not [s for s in squares if s[0] < right and s[2] > left and s[1] < bottom and s[3] > top], words
    bars = re.findall(r"<title>(\w+): slow drift (\d\.\d{3}) of the variance of its readings",
                      figures.render_figure("drift-shares"))
    assert {symbol for symbol, _ in bars} == set(PAPER_SENSOR_SYMBOLS) and len(bars) == 14
    assert [share for _, share in bars] == sorted((share for _, share in bars), reverse=True)
    assert (bars[0], bars[-1], dict(bars)["T50"]) == (("Nc", "0.964"), ("P15", "0.077"), "0.800")
    marks = re.findall(r"<title>(\w+) and (\w+): correlation (-?\d\.\d{3}), noise limit (\d\.\d{3})</title>",
                       figures.render_figure("noise-limit"))
    assert len(marks) == 91 and len({(first, second) for first, second, _, _ in marks}) == 91
    assert ("Nf", "NRf", "0.826", "0.820") in marks


def _node_groups(drawn: str) -> dict[str, str]:
    """Each sensor drawn in a graph figure, with the markup of its own group."""
    import re

    groups = {}
    for group in re.findall(r"<g>(.*?)</g>", drawn, flags=re.S):
        # The sensor's name is the one bold label inside its group.
        name = re.search(r'font-weight="600"[^>]*>([^<]+)</text>', group)
        if name:
            groups[name.group(1)] = group
    return groups


def _ringed(drawn: str) -> set[str]:
    """The sensors a graph figure draws a dashed ring round."""
    return {
        name for name, group in _node_groups(drawn).items() if "stroke-dasharray" in group
    }


def test_the_notebook_map_counts_what_the_pipeline_really_produces(raw_dir: Path):
    """The map of notebook 01 must agree with the pipeline it describes.

    The figure exists so a reader can see the whole chain at once. That is
    only worth having if its numbers are the pipeline's own, so they are
    compared against a real run here rather than against anything written
    down.
    """
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.data.pipeline import run_preprocessing

    prepared = run_preprocessing(PreprocessingConfig(), data_dir=raw_dir)
    drawn = figures.render_figure("notebook-map")
    assert drawn.startswith("<svg")
    assert "figure-notice" not in drawn

    def spaced(value: int) -> str:
        return f"{value:,}".replace(",", " ")

    windows = len(prepared.train) + len(prepared.validation)
    # The three sets the notebook ends with, drawn as the shapes it saves.
    width = prepared.train.features.shape[2]
    assert f"({spaced(len(prepared.train))}, 14, {width})" in drawn
    assert f"({spaced(len(prepared.validation))}, 14, {width})" in drawn
    assert f"({spaced(len(prepared.test))}, 14, {width})" in drawn
    # The total before the split, and the size of the graph the same run built.
    assert spaced(windows) in drawn
    nodes = prepared.diagnostics["graph"]["n_nodes"]
    assert f"{nodes} by {nodes}" in drawn


def test_the_notebook_map_needs_the_nasa_files_rather_than_inventing_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(figures, "raw_data_dir", lambda: tmp_path)
    drawn = figures.render_figure("notebook-map")
    assert "figure-notice--data" in drawn
    assert "<svg" not in drawn


def test_the_map_survives_into_the_page_the_site_builds_from_the_notebook(
    root: Path, raw_dir: Path, tmp_path: Path
):
    """The map has to reach the reader, not just sit in the notebook file.

    It went missing once: the cell displayed an SVG object, and nbconvert's
    HTML exporter drops an image/svg+xml output while keeping a text/html one,
    so the notebook held the picture and the website showed nothing where it
    should have been. Nothing failed; the figure was simply absent.
    """
    pytest.importorskip("nbconvert")
    import subprocess
    import sys

    from thesis_gnn_rul_xai.docsite import notebooks

    # Notebooks are committed without outputs, so run notebook 01 first.
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                    "--output-dir", str(tmp_path), str(root / "notebooks" / "01_preprocessing_fd001.ipynb")],
                   check=True, capture_output=True)
    body = notebooks.render_notebook(str(tmp_path / "01_preprocessing_fd001.ipynb"), root=tmp_path)
    assert "What notebook 01 does" in body, (
        "the pipeline map is not in the page the site builds from notebook 01"
    )


def test_the_message_passing_figure_stops_where_the_graph_stops():
    """The sensors marked as never reached are exactly those more than three edges from P15."""
    from thesis_gnn_rul_xai.graph.adjacency import (
        adjacency_report,
        build_physics_adjacency,
        pairs_beyond_reach,
    )

    matrix, symbols = build_physics_adjacency()
    far = {
        b if a == "P15" else a
        for a, b, _ in pairs_beyond_reach(matrix, symbols, 3)
        if "P15" in (a, b)
    }
    assert far, "the graph no longer has a sensor beyond three layers from P15"
    drawn = figures.render_figure("message-passing")
    groups = _node_groups(drawn)
    assert len(groups) == len(symbols)
    assert {name for name, group in groups.items() if "never" in group} == far
    # The sensor whose removal splits the graph is ringed here as well, so a
    # page can show this drawing without the plain one beside it.
    report = adjacency_report(matrix, symbols)
    assert _ringed(drawn) == set(report["articulation_points"])


def test_the_architecture_figure_prints_the_real_parameter_counts():
    """Each box's count is read from the built network, one box per row of layer_summary, the stage inside Input."""
    import re

    pytest.importorskip("torch")
    from thesis_gnn_rul_xai.config import PreprocessingConfig
    from thesis_gnn_rul_xai.graph.adjacency import (
        build_physics_adjacency,
        normalize_adjacency,
    )
    from thesis_gnn_rul_xai.models.estgnn import ESTGNN

    matrix, _ = build_physics_adjacency()
    model = ESTGNN(
        normalize_adjacency(matrix, method="row"),
        window_size=PreprocessingConfig().window_size,
    )
    rows = model.layer_summary()
    assert rows[0]["layer"] == "Input"
    expected = [(row["layer"], row["parameters"]) for row in rows]

    drawn = figures.render_figure("architecture")
    assert "figure-notice" not in drawn
    # Every box starts with its rectangle; its name is the 13-unit label and its
    # count the bold 10-unit one.
    boxes = drawn.split("<rect ")[1:]
    drawn_counts = [
        (
            re.search(r'font-size="13"[^>]*>([^<]+)</text>', box).group(1),
            re.search(r'font-size="10" font-weight="600"[^>]*>([^<]+)</text>', box).group(1),
        )
        for box in boxes
    ]
    assert drawn_counts == [
        (layer, f"{int(count):,}".replace(",", " ")) for layer, count in expected
    ]
    assert "w/o LSTM" in boxes[0]


# -- the taught pages ------------------------------------------------------


def test_every_figure_a_taught_page_asks_for_exists(root: Path):
    import re

    known = set(figures.figure_names())
    pages = sorted((root / "docs" / "learn").glob("*.md")) + sorted((root / "docs" / "resources").glob("*.md"))
    for page in pages:
        for name in re.findall(r"\{\{\s*figure:([a-z0-9-]+)\s*\}\}", page.read_text(encoding="utf-8")):
            assert name in known, f"{page.name} asks for unknown figure {name!r}"


def test_sensor_selection_uses_real_column_names_without_invented_readings():
    import xml.etree.ElementTree as ET

    from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS, SENSORS

    svg = ET.fromstring(figures.draw_sensor_selection())
    groups = list(svg.iter("{http://www.w3.org/2000/svg}g"))
    source = [g for g in groups if "select-source" in g.attrib.get("class", "")]
    picked = [g for g in groups if g.attrib.get("class") == "select-picked"]
    ns = "{http://www.w3.org/2000/svg}text"
    assert [g.find(ns).text for g in source] == [s.symbol for s in SENSORS]
    assert [g.find(ns).text for g in picked] == list(PAPER_SENSOR_SYMBOLS)
    assert all(len(list(g.iter(ns))) == 1 for g in source + picked)
    source_sizes = {
        g.find(ns).text: g.find("{http://www.w3.org/2000/svg}rect").attrib for g in source
    }
    for column in picked:
        original = source_sizes[column.find(ns).text]
        selected = column.find("{http://www.w3.org/2000/svg}rect").attrib
        assert (selected["width"], selected["height"]) == (original["width"], original["height"])
        assert 250 + float(selected["height"]) < float(svg.attrib["viewBox"].split()[3])


def test_old_xai_section_links_redirect_to_existing_subpage_headings(root: Path):
    import re

    script = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    mapping = script.split("var XAI_MOVED_SECTIONS = {", 1)[1].split("};", 1)[0]
    for old, destination in re.findall(r'"([^"]+)": "([^"]+)"', mapping):
        name, anchor = destination.split("#")
        assert old
        page = root / "docs/learn" / name
        rendered = markup.render_markdown(page.read_text(encoding="utf-8"), source_path=page.as_posix())
        assert anchor in {heading.anchor for heading in rendered.headings}


def test_merged_data_sections_keep_old_bookmarks(root: Path):
    """Old tutorials reach one canonical section, without retaining duplicate headings."""
    import re

    script = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    mapping = script.split("var DATA_MOVED_SECTIONS = {", 1)[1].split("};", 1)[0]
    aliases = dict(re.findall(r'"([^"]+)": "([^"]+)"', mapping))
    assert "01_the_problem.md#only-14-of-the-21-sensors" in aliases
    assert aliases["04_the_pipeline.md#4--cap-the-labels"] == "04_the_pipeline.md#1--cap-the-labels"
    for old, destination in aliases.items():
        assert old != destination
        assert destination not in aliases
        filename, anchor = destination.split("#")
        path = "docs/learn/" + filename
        rendered = markup.render_markdown((root / path).read_text(encoding="utf-8"), source_path=path)
        assert anchor in {heading.anchor for heading in rendered.headings}, destination


def test_document_is_ready_for_section_scroll_only_after_figures_load(root: Path):
    """A slow figure must not move a heading after a Read more link has aligned it."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to check asynchronous document loading.")
    script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('node:assert/strict');
const source = fs.readFileSync('src/thesis_gnn_rul_xai/docsite/assets/app.js', 'utf8');
const holders = ['smoothing', 'windowing'].map(figure => ({dataset: {figure}, innerHTML: ''}));
const pending = [];
const context = {
  window: {location: {hash: '#/doc/example.md#section'}},
  content: {querySelectorAll: () => holders, querySelector: () => ({})},
  fetch: () => new Promise(resolve => pending.push(resolve)),
  get: () => Promise.resolve({html: '<h2>Example</h2>', path: 'example.md', headings: [], title: 'Example'}),
  expandFigures: text => text, breakablePath: text => text, escapeHtml: text => text,
  fullSectionLinks: () => {}, wrapTables: () => {}, buildToc: () => {}, setTitle: () => {},
  typeset: () => Promise.resolve(), LOG_PATH: 'assumptions', showError: error => {throw Error(error);}
};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('  function fillFigures('),
                            source.indexOf('  // Every table gets')), context);
vm.runInContext(source.slice(source.indexOf('  function viewDocument('),
                            source.indexOf('  function loadLog(')), context);
(async () => {
  let ready = false;
  const loading = context.viewDocument('example.md').then(() => { ready = true; });
  await Promise.resolve();
  assert.equal(pending.length, 2);
  assert.equal(ready, false);
  pending[0]({text: () => Promise.resolve('<svg>first</svg>')});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(holders[0].innerHTML, '<svg>first</svg>');
  assert.equal(ready, false);
  pending[1]({text: () => Promise.resolve('<svg>second</svg>')});
  await loading;
  assert.equal(ready, true);
  assert.equal(holders[1].innerHTML, '<svg>second</svg>');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([node, "-e", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_a_figure_placeholder_inside_code_stays_text(root: Path):
    """The page turns {{figure:name}} into a figure only where it stands as a
    paragraph of its own; one written inside code, to show the syntax, once
    became an error box in the middle of a sentence."""
    import re

    script = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    pattern = re.compile(re.search(r"var FIGURE_PATTERN = /(.+)/gi;", script).group(1), re.IGNORECASE)
    html = markup.render_markdown(
        "{{figure:smoothing}}\n\nWrite `{{figure:name}}` on a line of its own.\n", source_path="x.md").html
    assert pattern.findall(html) == ["smoothing"]


def test_the_menu_becomes_a_drawer_at_one_width_everywhere(root: Path):
    """The stylesheet, the first-paint script and the page's script each decide
    where the menu turns into a drawer; they must agree, or the menu opens
    beside the page in one and over it in another."""
    import re

    assets = root / "src/thesis_gnn_rul_xai/docsite/assets"
    widths = [
        re.search(r'var narrowScreen = window\.matchMedia\("\(max-width: (\d+)px\)"\)',
                  (assets / "app.js").read_text(encoding="utf-8")).group(1),
        re.search(r'var narrow = window\.matchMedia\("\(max-width: (\d+)px\)"\)',
                  (assets / "shell.html").read_text(encoding="utf-8")).group(1),
        re.search(r"@media \(max-width: (\d+)px\) \{\s*\.sidebar \{\s*position: fixed",
                  (assets / "app.css").read_text(encoding="utf-8")).group(1),
    ]
    assert widths == ["1199"] * 3
    # The open menu takes the contents list's room only where it stands
    # beside the page; as a drawer over the page it takes none.
    beside = re.search(r'@media \(min-width: (\d+)px\) and \(max-width: \d+px\) \{ html\[data-nav="open"\] \.toc',
                       (assets / "app.css").read_text(encoding="utf-8")).group(1)
    assert int(beside) == int(widths[0]) + 1


def test_desktop_scroll_is_contained_and_resets_when_a_document_changes(root: Path):
    import re

    assets = root / "src/thesis_gnn_rul_xai/docsite/assets"
    css = (assets / "app.css").read_text(encoding="utf-8")
    script = (assets / "app.js").read_text(encoding="utf-8")
    frame = css.split("/* Desktop uses one screen-sized frame.", 1)[1]
    desktop = re.search(r"@media \(min-width: (\d+)px\)", frame).group(1)
    assert f'var desktopFrame = window.matchMedia("(min-width: {desktop}px)")' in script
    assert "body { height: 100dvh; display: flex; flex-direction: column; overflow: hidden; }" in frame
    assert ".layout { flex: 1 1 0; min-height: 0; align-items: stretch; overflow: hidden; }" in frame
    assert ".content { min-height: 0; overflow-y: auto;" in frame
    assert ".content:has(.pg-design) { height: auto; min-height: 0; overflow: hidden; }" in frame
    assert 'content.scrollTo({ top: 0, behavior: "instant" })' in script
    assert "root: desktopFrame.matches ? content : null" in script
    assert ".pg-data-table-wrap { position: relative;" in css
    assert ".pg-data-table caption.visually-hidden { top: 0; left: 0; }" in css


def test_the_page_scripts_parse_in_older_safari(root: Path):
    """A lookbehind in a regular expression stops Safari before 16.4 from
    reading the whole file it is in, and with it every page of the site."""
    assets = root / "src/thesis_gnn_rul_xai/docsite/assets"
    for name in ("app.js", "playground.js"):
        text = (assets / name).read_text(encoding="utf-8")
        assert "(?<=" not in text and "(?<!" not in text, name


def test_the_taught_pages_do_not_use_an_identifier_the_log_does_not_have(root: Path):
    import re

    known = {entry.identifier for entry in results.load_entries(root)}
    for page in sorted((root / "docs" / "learn").glob("*.md")):
        text = page.read_text(encoding="utf-8")
        for identifier in set(re.findall(r"\b([AF]-\d{2})\b", text)):
            assert identifier in known, f"{page.name} cites unknown entry {identifier}"


# -- the server ------------------------------------------------------------


def test_the_site_reports_what_this_machine_can_do(root: Path):
    from thesis_gnn_rul_xai.docsite.server import site_state

    state = site_state(root)
    assert set(state) >= {"commit", "torch", "jupyter", "hasFD001", "stale"}
    assert isinstance(state["hasFD001"], bool)
    assert isinstance(state["stale"], bool)
    assert json.dumps(state)  # the browser has to be able to read it


@pytest.fixture(scope="module")
def live_site(root: Path):
    """The site serving this repository on a free port, stopped afterwards."""
    import threading
    from http.server import ThreadingHTTPServer

    from thesis_gnn_rul_xai.docsite.server import DocsHandler

    handler = type("RepositoryHandler", (DocsHandler,), {"root": root})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url: str) -> tuple[int, dict]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as refused:
        return refused.code, json.loads(refused.read())


def test_a_menu_page_goes_by_its_menu_name_in_its_heading_and_its_tab(live_site: str):
    status, doc = _get(f"{live_site}/api/doc?path=docs/learn/01_the_problem.md")
    assert status == 200
    assert doc["title"] == "Data"
    first = doc["html"].split("</h1>")[0]
    assert first.startswith("<h1 ") and ">Data<a" in first
    assert "words" not in doc  # the reading time is kept, its word count is not


def test_a_page_outside_the_menu_keeps_its_own_heading(live_site: str, root: Path):
    status, doc = _get(f"{live_site}/api/doc?path=README.md")
    assert status == 200
    own = markup.render_markdown(catalog.read_document("README.md", root)).title
    assert doc["title"] == own
    assert doc["minutes"] is None


def test_a_notebook_page_goes_by_its_menu_name(live_site: str):
    pytest.importorskip("nbconvert")
    status, notebook = _get(
        f"{live_site}/api/notebook?path=notebooks/xai/02_occlusion_fd001.ipynb"
    )
    assert status == 200
    assert notebook["title"] == "Occlusion: hiding one sensor"
    assert "css" not in notebook  # its code is coloured by the site's own stylesheet
    assert notebook["html"].count("<h1") == 1
    assert ">Occlusion: hiding one sensor<a class=\"anchor-link\"" in notebook["html"]


def test_a_source_file_is_named_by_its_path_and_shown_without_a_language_badge(
    live_site: str,
):
    path = "src/thesis_gnn_rul_xai/graph/adjacency.py"
    status, file = _get(f"{live_site}/api/source?path={path}")
    assert status == 200
    assert file["title"] == path
    assert "code-language" not in file["html"]
    assert '<span class="k">' in file["html"]  # still coloured


def test_the_paper_route_serves_only_pdfs_from_the_references_folder(live_site: str, root: Path):
    import urllib.error
    import urllib.request

    def fetch(path: str) -> tuple[int, str, bytes]:
        try:
            with urllib.request.urlopen(f"{live_site}/api/paper?path={path}", timeout=60) as response:
                return response.status, response.headers["Content-Type"], response.read()
        except urllib.error.HTTPError as refused:
            return refused.code, refused.headers["Content-Type"], refused.read()

    # Anything outside docs/references/, or not a PDF, is refused.
    for path in ("README.md", "docs/references/manifest.json", "../outside.pdf"):
        assert fetch(path)[0] == 404, path
    # A paper that is not on this computer is a page saying how to get it.
    status, kind, body = fetch("docs/references/not_a_cited_paper.pdf")
    assert status == 404 and kind.startswith("text/html")
    assert b"fetch_references.py" in body
    held = sorted((root / "docs" / "references").glob("*.pdf"))
    if not held:
        pytest.skip("No paper here; python scripts/fetch_references.py downloads them.")
    status, kind, body = fetch(f"docs/references/{held[0].name}")
    assert (status, kind) == (200, "application/pdf")
    assert body == held[0].read_bytes()


def test_the_routes_only_the_removed_pages_used_are_gone(live_site: str):
    for route in ("/api/graph", "/api/model"):
        status, answer = _get(live_site + route)
        assert status == 404, route
        assert "No route" in answer["error"]
    status, log = _get(f"{live_site}/api/results")
    assert status == 200
    # What the entry links and the log's re-check result need, and nothing more.
    assert set(log) == {"entries", "verification"}
    assert log["entries"]


def test_every_old_address_is_sent_to_a_page_that_exists(root: Path):
    import re

    script = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    moved = dict(re.findall(r'"((?:explore/)?[a-z]+)": "(#/[^"]+)"', script))
    assert set(moved) == {
        "explore/graph",
        "figures",
        "explore/architecture",
        "explore/results",
        "explore/assumptions",
    }
    listed = catalog.build_catalog(root).by_path
    for old, new in moved.items():
        target = new.removeprefix("#/doc/").removeprefix("#/")
        assert target in listed or (root / target).is_file(), (old, new)


def test_a_second_server_cannot_take_a_port_another_server_already_holds():
    """Windows would otherwise let both listen, and the older one can answer with older code."""
    from thesis_gnn_rul_xai.docsite.server import DocsHandler, DocsServer

    first = DocsServer(("127.0.0.1", 0), DocsHandler)
    try:
        with pytest.raises(OSError):
            # If this ever succeeds the port is shared, which is the bug; close
            # it so the test fails on the assertion rather than on a leak.
            DocsServer(("127.0.0.1", first.server_address[1]), DocsHandler).server_close()
    finally:
        first.server_close()


def test_the_site_notices_when_its_own_code_changed_after_it_started():
    """A server loads its Python once; a file edited after that is a change it is not serving."""
    import time

    from thesis_gnn_rul_xai.docsite.server import code_changed_since

    assert code_changed_since(0.0) is True
    assert code_changed_since(time.time() + 3600) is False


# -- every figure drawn, and what a failed import is reported as ------------


@pytest.mark.parametrize("name", figures.figure_names())
def test_every_figure_draws_when_what_it_reads_is_present(
    name: str, request: pytest.FixtureRequest
):
    """Each figure is drawn for real, skipping only when the files, PyTorch or the stored run it reads are absent."""
    from thesis_gnn_rul_xai.docsite import worked_example

    figure = next(figure for figure in figures.FIGURES if figure.name == name)
    if figure.needs_data:
        request.getfixturevalue("raw_dir")  # skips, pointing at the download
    if figure.needs_torch:
        pytest.importorskip("torch")
    stored = project_root() / "reports" / worked_example.RUN
    if figure.draw is worked_example.draw and not stored.is_dir():
        pytest.skip(f"The worked example reads the stored run {stored.name}, which is absent.")
    drawn = figures.render_figure(name)
    assert "figure-notice" not in drawn, drawn[:400]
    assert drawn.startswith(("<svg", "<div")), drawn[:80]


@pytest.mark.parametrize("name", ["architecture", "worked-example"])
def test_a_missing_pytorch_is_reported_as_missing_pytorch(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    """A figure that imports PyTorch, with PyTorch unimportable, asks for PyTorch."""
    import sys

    from thesis_gnn_rul_xai.docsite import worked_example

    # A None entry makes Python refuse that import as if the library were not
    # installed; removing the network's module makes the architecture figure
    # import it, and with it PyTorch, again. Both are put back after the test.
    # The worked example keeps its last trace, so that is emptied to make it
    # import PyTorch again; it is recomputed the next time it is asked for.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "thesis_gnn_rul_xai.models.estgnn", raising=False)
    worked_example.trace.cache_clear()
    drawn = figures.render_figure(name)
    assert "figure-notice--torch" in drawn, drawn[:400]
    assert "PyTorch is needed" in drawn


@pytest.mark.parametrize("name", ["smoothing", "worked-example"])
def test_a_failed_import_of_anything_else_is_not_blamed_on_pytorch(
    name: str, monkeypatch: pytest.MonkeyPatch,
):
    """A module of this repository that cannot be imported is named, not reported as missing PyTorch or missing files."""
    import sys

    from thesis_gnn_rul_xai.docsite import worked_example

    if name == "worked-example":
        # It imports PyTorch before the smoothing module, so without PyTorch
        # it would rightly stop there and never reach the renamed module.
        pytest.importorskip("torch")
    # As if data/smoothing/ had been renamed and the figures that use it not told.
    monkeypatch.setitem(sys.modules, "thesis_gnn_rul_xai.data.smoothing", None)
    worked_example.trace.cache_clear()
    drawn = figures.render_figure(name)
    assert "figure-notice--error" in drawn, drawn[:400]
    assert "thesis_gnn_rul_xai.data.smoothing" in drawn
    assert "PyTorch" not in drawn
    assert "FD001 files" not in drawn


@pytest.mark.parametrize("module, is_pytorch", [
    ("torch", True),
    ("torch.nn", True),
    ("torchvision", False),
    ("thesis_gnn_rul_xai.models.estgnn", False),
])
def test_only_pytorch_and_its_parts_count_as_missing_pytorch(
    module: str, is_pytorch: bool, monkeypatch: pytest.MonkeyPatch
):
    """The check reads the name of the module that failed, so a name merely starting with torch does not count."""

    def draw() -> str:
        raise ModuleNotFoundError(f"No module named {module!r}", name=module)

    monkeypatch.setitem(figures._BY_NAME, "broken", figures.Figure("broken", draw))
    drawn = figures.render_figure("broken")
    assert ("figure-notice--torch" in drawn) is is_pytorch
    assert ("figure-notice--error" in drawn) is not is_pytorch


def test_the_engine_drawing_takes_each_stations_sensors_from_the_sensor_table():
    """Each sensor named at a station sits there in the table, and the footnote names exactly the kept sensors left out."""
    import re
    import xml.etree.ElementTree as ET

    from thesis_gnn_rul_xai.data.sensors import PAPER_SENSOR_SYMBOLS, SENSORS

    station_of = {sensor.symbol: sensor.station for sensor in SENSORS}
    stations = set(station_of.values())
    svg = ET.fromstring(figures.render_figure("engine"))
    texts = [text.text or "" for text in svg.iter("{http://www.w3.org/2000/svg}text")]
    # A station's name is followed by its kept sensors, then its dropped ones.
    drawn = {
        text: (texts[index + 1].split(), texts[index + 2].split())
        for index, text in enumerate(texts)
        if text in stations
    }
    assert drawn, "the engine drawing names no station of the sensor table"
    for station, (kept, dropped) in drawn.items():
        assert set(kept) | set(dropped) == {s for s, at in station_of.items() if at == station}
        assert set(kept) <= set(PAPER_SENSOR_SYMBOLS)
        assert not set(dropped) & set(PAPER_SENSOR_SYMBOLS)

    shown = {symbol for kept, _ in drawn.values() for symbol in kept}
    left_out = {symbol for symbol in PAPER_SENSOR_SYMBOLS if symbol not in shown}
    footnote = next(text for text in texts if "are not drawn" in text)
    count = figures._word(len(left_out)).capitalize()
    assert footnote.startswith(f"{count} of the {len(PAPER_SENSOR_SYMBOLS)} "), footnote
    groups = re.findall(r"the ([a-z ]+?) \(([^)]*)\)", footnote)
    assert {s for _, names in groups for s in names.split(", ")} == left_out
    # Each group's words share one with the station of every sensor in it.
    for words, names in groups:
        for symbol in names.split(", "):
            assert set(words.split()) & set(station_of[symbol].lower().split()), symbol


def test_the_data_pages_engine_is_as_narrow_as_any_figure_and_only_it_colours_the_shafts(root: Path):
    """The engine may shrink to 820 pixels, the least any figure takes, and its two shaft colours are the Data page's alone."""
    assets = root / "src" / "thesis_gnn_rul_xai" / "docsite" / "assets"
    css = (assets / "app.css").read_text(encoding="utf-8")
    script = (assets / "engine-view.js").read_text(encoding="utf-8")

    # A figure's box on a documentation page is 822 pixels wide inside where the text's line is 848. At 860,
    # its least width until 2026-11-15, the engine left 38 of its pixels out of sight there.
    drawing = re.search(r"\.ev-drawing\s*\{([^}]*)\}", css).group(1)
    figure = re.search(r"\.prose \.figure-svg\s*\{([^}]*)\}", css).group(1)
    assert re.search(r"min-width: (\d+)px", drawing).group(1) == "820"
    assert re.search(r"min-width: (\d+)px", figure).group(1) == "820"

    # Blue and orange already mean a positive and a negative share under Explain predictions, so there
    # the engine stays grey: the only rules that colour a shaft's parts name the Data page's figure.
    shafts = dict(re.findall(r"(?m)^([^{}\n]*\.ev-(?:lp|hp))\s*\{([^}]*)\}", css))
    assert set(shafts) == {'.figure[data-figure="engine"] .ev-lp', '.figure[data-figure="engine"] .ev-hp'}
    assert "fill: var(--fig-accent); fill-opacity: .84" in shafts['.figure[data-figure="engine"] .ev-lp']
    assert "fill: var(--fig-warn); fill-opacity: .84" in shafts['.figure[data-figure="engine"] .ev-hp']

    # As drawn, each colour is 84 parts in 100 of itself over the figure's background, light theme first, and
    # stands out from that background by more than the 3 to 1 a drawn shape needs.
    def tokens(name: str) -> list[str]:
        return re.findall(rf"--{name}:\s*(#[0-9a-fA-F]{{6}})", css)

    def over(colour: str, ground: str) -> str:
        return "#" + "".join(f"{round(int(colour[i:i + 2], 16) * 0.84 + int(ground[i:i + 2], 16) * 0.16):02x}"
                             for i in (1, 3, 5))

    grounds = tokens("panel")
    assert len(grounds) == 2 and "background: var(--panel)" in css.split("\n.figure {", 1)[1].split("}", 1)[0]
    drawn = {name: [over(colour, ground) for colour, ground in zip(tokens(name), grounds, strict=True)]
             for name in ("fig-accent", "fig-warn")}
    assert drawn == {"fig-accent": ["#4177b5", "#6198cf"], "fig-warn": ["#ca6c42", "#c68158"]}
    ratios = {name: [round(markup.contrast_ratio(colour, ground), 1) for colour, ground in zip(pair, grounds, strict=True)]
              for name, pair in drawn.items()}
    assert ratios == {"fig-accent": [4.3, 5.7], "fig-warn": [3.4, 5.5]}
    # The key that says what the two colours mean is drawn with them, on the Data page only.
    guide = script.split("function mountGuide", 1)[1].split("function sensorTips", 1)[0]
    overlay = script.split("function graphPicture", 1)[1].split("function selection", 1)[0]
    assert "names(true)" in guide and "names(true)" not in overlay
    assert "names(false)" in overlay
    # A quiet marker, one that is not selected or not on the chosen walk, fades its rim, its tint and
    # its words and keeps a solid base, so a connection that ends on it does not show through its name.
    quiet = {selector.strip(): body.strip() for selector, body in
             re.findall(r"(?m)^(\.ev-node\.is-quiet[^{}\n]*)\{([^}]*)\}", css)}
    assert quiet[".ev-node.is-quiet .ev-node-base"] == "stroke-opacity: .38;"
    assert quiet[".ev-node.is-quiet .ev-node-value, .ev-node.is-quiet text"] == "opacity: .38;"
    assert '" opacity="' not in overlay.split('class="ev-node', 1)[1].split("\n", 1)[0]


@pytest.mark.parametrize("area", [(figures._WIDTH, figures._HEIGHT), (1000.0, 600.0)])
def test_the_playground_graph_is_handed_the_area_its_positions_were_scaled_to(
    area: tuple[float, float], monkeypatch: pytest.MonkeyPatch
):
    """The playground draws the sensor graph from the figures' positions, so it takes their drawing area from them too."""
    # A second area proves the playground reads the figures' two numbers
    # rather than keeping a copy that happens to agree with them today.
    monkeypatch.setattr(figures, "_WIDTH", area[0])
    monkeypatch.setattr(figures, "_HEIGHT", area[1])
    graph = playground.options()["graph"]
    assert (graph["width"], graph["height"]) == area
    for x, y in graph["positions"].values():
        assert 0 <= x <= graph["width"] and 0 <= y <= graph["height"]


def test_an_old_address_of_the_log_or_an_audit_opens_where_the_page_went(root: Path):
    """The log became one file per entry, and the audits moved to docs/audits/, on 2026-10-03."""
    import re

    script = (root / "src/thesis_gnn_rul_xai/docsite/assets/app.js").read_text(encoding="utf-8")
    old_log = re.search(r'var OLD_LOG = "([^"]+)";', script).group(1)
    assert not (root / old_log).exists()
    block = script.split("var MOVED_DOCS = {", 1)[1].split("};", 1)[0]
    moved = dict(re.findall(r'"(docs/[^"]+)": "(docs/[^"]+)"', block))
    assert len(moved) == 5
    for old, new in moved.items():
        assert not (root / old).exists() and (root / new).is_file(), (old, new)
    # An entry's old anchor, such as #a-07--each-sensor-node-..., names its code first.
    pattern = re.search(r"var entry = /(.+?)/\.exec\(fragment\);", script).group(1)
    match = re.match(pattern, "a-07--each-sensor-node-carries-the-last-cycle-of-its-window")
    assert match and match.group(1).upper() + "-" + match.group(2) == "A-07"
    assert re.match(pattern, "why-this-file-exists") is None


def test_a_link_whose_words_are_only_a_code_is_drawn_like_a_code_in_prose():
    """The index tables link each code to its file; the site draws it as it draws "A-07" in a sentence."""
    rendered = markup.render_markdown(
        "| ID |\n|----|\n| [A-07](A-07.md) |\n| [~~A-08~~](A-08.md) |\n\nSee [the entry](A-07.md).",
        source_path="docs/assumptions/README.md",
    )
    assert '<a class="identifier" href="#/doc/docs/assumptions/A-07.md">A-07</a>' in rendered.html
    assert '<a class="identifier" href="#/doc/docs/assumptions/A-08.md"><del>A-08</del></a>' in rendered.html
    assert '<a href="#/doc/docs/assumptions/A-07.md">the entry</a>' in rendered.html

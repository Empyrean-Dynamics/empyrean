"""Tests for the agentdocs generator (docs -> SKILL.md tail, references, llms.txt).

These are fast and self-contained: no kernels, no network. They import the
extension module directly from ``empyrean-py/docs/_ext`` rather than through
Sphinx, and they double as the docs-vs-package drift guard (``api_index``).
"""

import inspect
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import empyrean
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "empyrean-py" / "docs" / "_ext"))

import agentdocs  # noqa: E402  (path to _ext is set up just above)

DOCS = REPO / "empyrean-py" / "docs"
SKILL_DIR = REPO.joinpath("plugins", "empyrean", "skills", "empyrean")

STALE_MSG = (
    "plugins/empyrean/skills/empyrean is stale: run `make html` in empyrean-py/docs "
    "(or `python empyrean-py/docs/_ext/agentdocs.py --skill`) and include the result"
)

EXPECTED_ORDER = [
    "index",
    "about",
    "cookbook/propagation",
    "cookbook/impact-probability",
    "cookbook/orbit-determination",
    "cookbook/sensitivity",
    "cookbook/observability",
    "cookbook/data-setup",
    "cookbook/command-line",
    "agents",
    "reference/frames-units",
    "reference/glossary",
    "reference/validation",
    "api",
]

FORBIDDEN = ("{func}", "{class}", "{doc}", "toctree")


def _titles():
    """Map every docname to its page title using only the public helpers."""
    return {
        docname: agentdocs.page_title((DOCS / (docname + ".md")).read_text(encoding="utf-8"))
        for docname in agentdocs.page_order(DOCS)
    }


def _skill(name="empyrean", desc="A short skill description.", body="Use `empyrean.propagate`."):
    """Build a minimal SKILL.md text (head + empty generated region) for head checks."""
    return (
        f'---\nname: {name}\ndescription: "{desc}"\n---\n\n'
        f"# empyrean\n\n{body}\n\n{agentdocs.START_MARKER}\n{agentdocs.END_MARKER}\n"
    )


# ── (a) strip_myst ───────────────────────────────────────────────────


def test_strip_myst_tilde_role_keeps_qualified_name():
    assert agentdocs.strip_myst("{func}`~empyrean.propagate`") == "`empyrean.propagate`"
    assert agentdocs.strip_myst(":class:`~empyrean.Session`") == "`empyrean.Session`"


def test_strip_myst_removes_toctree_block():
    text = "before\n\n```{toctree}\n:maxdepth: 2\n\nabout\napi\n```\n\nafter"
    out = agentdocs.strip_myst(text)
    assert "toctree" not in out
    assert "about\napi" not in out
    assert "before" in out and "after" in out


def test_strip_myst_note_becomes_blockquote():
    out = agentdocs.strip_myst("```{note}\nBe careful here.\n```")
    assert "**Note:**" in out
    assert out.strip().startswith(">")


def test_strip_myst_flattens_tab_set():
    text = "::::{tab-set}\n:::{tab-item} Python\ncode here\n:::\n::::"
    out = agentdocs.strip_myst(text)
    assert "**Python**" in out
    assert ":::" not in out
    assert "tab-set" not in out
    assert "code here" in out


def test_strip_myst_leaves_python_fence_untouched():
    fence = "```python\nx = 1  # {func}`not a role`\n```"
    assert agentdocs.strip_myst(fence) == fence


def test_strip_myst_idempotent_on_plain_markdown():
    plain = "# Title\n\nJust prose here.\n\n- item one\n- item two\n"
    once = agentdocs.strip_myst(plain)
    assert once == plain
    assert agentdocs.strip_myst(once) == once


# ── (b) page_order ───────────────────────────────────────────────────


def test_page_order_matches_toctree_and_files_exist():
    assert agentdocs.page_order(DOCS) == EXPECTED_ORDER
    for docname in EXPECTED_ORDER:
        assert (DOCS / (docname + ".md")).exists(), docname


# ── (c) api_index drift check ────────────────────────────────────────


def test_api_index_resolves_and_renders_propagate():
    index = agentdocs.api_index((DOCS / "api.md").read_text(encoding="utf-8"), empyrean)
    assert "## Pipeline entry points" in index
    prop = [line for line in index.splitlines() if line.startswith("`propagate(")]
    assert len(prop) == 1
    assert "orbits" in prop[0]
    assert "epochs" in prop[0]
    assert "*" in prop[0]
    assert "_builtsystem" not in index


def test_api_index_describes_each_class_in_a_whole_plain_sentence():
    """An entry is the docstring's first sentence, not its first line: a line
    stops where the source wraps and keeps the Sphinx markup."""
    index = agentdocs.api_index((DOCS / "api.md").read_text(encoding="utf-8"), empyrean)
    entries = re.findall(r"^`[A-Z]\w*`(?: \([^)]*\))?: (.+)$", index, re.MULTILINE)
    assert len(entries) > 180
    for text in entries:
        assert text.endswith((".", "!", "?")) and not MARKUP.search(text), text


# ── (d) check_skill_head ─────────────────────────────────────────────


def test_every_public_name_is_in_the_api_page():
    """The other direction of the drift check: a name the package exports, or a
    reader or writer of ``empyrean.io``, that ``api.md`` leaves out is in no
    reference page, no ``llms.txt`` and no agent's index."""
    groups = agentdocs.api_groups((DOCS / "api.md").read_text("utf-8"))
    listed = [name for _, names in groups for name in names]
    assert len(listed) == len(set(listed)), "a name is listed twice"

    def own(obj):
        module = getattr(obj, "__module__", None) or "empyrean"
        return module.split(".")[0] in {"empyrean", "_empyrean_rs"}

    exported = {
        f"empyrean.{name}"
        for name, obj in vars(empyrean).items()
        if not name.startswith("_") and not inspect.ismodule(obj) and own(obj)
    }
    files = {
        f"empyrean.io.{name}" for name in vars(empyrean.io) if name.startswith(("read_", "write_"))
    } - {"empyrean.io.read_ades"}
    assert len(exported) > 200 and len(files) >= 18
    assert not sorted((exported | files) - set(listed))


def test_check_skill_head_passes_on_checked_in_skill():
    agentdocs.check_skill_head((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"), empyrean)


def test_skill_md_at_most_500_lines():
    assert (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").count("\n") <= 500


def test_check_skill_head_rejects_wrong_name():
    with pytest.raises(ValueError):
        agentdocs.check_skill_head(_skill(name="not-empyrean"), empyrean)


def test_check_skill_head_rejects_overlong_description():
    with pytest.raises(ValueError):
        agentdocs.check_skill_head(_skill(desc="x" * 1100), empyrean)


def test_check_skill_head_rejects_unresolved_reference():
    with pytest.raises(ValueError):
        agentdocs.check_skill_head(_skill(body="Call `empyrean.does_not_exist_xyz`."), empyrean)


# ── (e) freshness ────────────────────────────────────────────────────


def test_skill_is_fresh(tmp_path):
    tmp_skill = tmp_path.joinpath("plugins", "empyrean", "skills", "empyrean")
    shutil.copytree(SKILL_DIR, tmp_skill)
    (tmp_path / "empyrean-py").mkdir()
    (tmp_path / "empyrean-py" / "docs").symlink_to(DOCS)
    # The generator reads the version from pyproject.toml beside the docs.
    pyproject = REPO / "empyrean-py" / "pyproject.toml"
    (tmp_path / "empyrean-py" / "pyproject.toml").symlink_to(pyproject)

    agentdocs.write_skill(tmp_path, empyrean)

    regenerated = sorted(p.relative_to(tmp_skill) for p in tmp_skill.rglob("*") if p.is_file())
    checked_in = sorted(p.relative_to(SKILL_DIR) for p in SKILL_DIR.rglob("*") if p.is_file())
    assert regenerated == checked_in, STALE_MSG
    for rel in regenerated:
        assert (tmp_skill / rel).read_bytes() == (SKILL_DIR / rel).read_bytes(), (
            f"{STALE_MSG} ({rel})"
        )


# ── (f) write_llms ───────────────────────────────────────────────────


def test_write_llms(tmp_path):
    agentdocs.write_llms(
        tmp_path, DOCS, empyrean, "https://docs.empyrean-dynamics.com", "9.9.9", "Test description."
    )
    llms = (tmp_path / "llms.txt").read_text(encoding="utf-8")
    assert llms.startswith("# empyrean")

    documentation = llms.split("## Documentation", 1)[1].split("## Verification", 1)[0]
    prefix = "](https://docs.empyrean-dynamics.com/"
    links = [
        line.split(prefix, 1)[1].split(")", 1)[0]
        for line in documentation.splitlines()
        if prefix in line
    ]
    assert links
    for rel in links:
        assert (tmp_path / rel).exists(), rel

    assert "validation_report.html" in llms
    assert "empyrean-scenarios" in llms

    full = (tmp_path / "llms-full.txt").read_text(encoding="utf-8")
    for title in _titles().values():
        assert ("# " + title) in full, title

    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            for token in FORBIDDEN:
                assert token not in text, f"{token} leaked into {path.name}"


def test_tail_states_the_documented_version():
    """The generated region opens with the version from pyproject.toml, not the venv."""
    fields = agentdocs._pyproject_project_fields(REPO / "empyrean-py" / "pyproject.toml")
    version = fields["version"]
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    tail = text.split("agentdocs:generated:start", 1)[1]
    assert "This skill documents empyrean " + version + "." in tail


# ── (g) canonical URLs, sitemap, meta tags ───────────────────────────

BASE = "https://docs.empyrean-dynamics.com"
EM_DASH = "\u2014"


def test_page_url_is_the_extensionless_form_cloudflare_answers_200_for():
    assert agentdocs.page_url(BASE, "index") == BASE + "/"
    assert agentdocs.page_url(BASE + "/", "index") == BASE + "/"
    assert agentdocs.page_url(BASE, "about") == BASE + "/about"
    assert agentdocs.page_url(BASE, "cookbook/propagation") == BASE + "/cookbook/propagation"
    assert agentdocs.page_url(BASE, "_modules/index") == BASE + "/_modules/"


def test_canonical_urls_never_end_in_html_or_name_pages_dev():
    names = [
        *agentdocs.page_order(DOCS),
        "genindex",
        "_generated/empyrean.Orbits",
        "_modules/index",
    ]
    for name in names:
        url = agentdocs.page_url(BASE, name)
        assert url.startswith(BASE + "/"), url
        assert not url.endswith(".html"), url
        assert "pages.dev" not in url, url


def test_sitemap_xml_is_valid_sorted_and_deduplicated():
    urls = [BASE + "/b", BASE + "/", BASE + "/a&b", BASE + "/b"]
    xml = agentdocs.sitemap_xml(urls)
    root = ET.fromstring(xml)
    ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    locs = [el.text for el in root.iter(ns + "loc")]
    assert locs == sorted({BASE + "/b", BASE + "/", BASE + "/a&b"})
    for loc in locs:
        assert not loc.endswith(".html") and "pages.dev" not in loc


def test_sitemap_of_every_docs_page_has_no_html_or_pages_dev():
    urls = [agentdocs.page_url(BASE, name) for name in agentdocs.page_order(DOCS)]
    xml = agentdocs.sitemap_xml(urls)
    assert ".html" not in xml and "pages.dev" not in xml
    assert xml.count("<loc>") == len(EXPECTED_ORDER)


def test_meta_tags_carry_canonical_description_and_open_graph():
    tags = agentdocs.meta_tags(BASE + "/about", 'About "empyrean"', "Fast <orbits> & more.")
    assert '<link rel="canonical" href="' + BASE + '/about" />' in tags
    assert '<meta name="description" content="Fast &lt;orbits&gt; &amp; more." />' in tags
    assert 'property="og:title" content="About &quot;empyrean&quot;"' in tags
    assert 'property="og:description"' in tags
    assert 'property="og:url" content="' + BASE + '/about"' in tags
    assert 'property="og:type" content="website"' in tags


def test_page_summaries_cover_every_page_and_reuse_the_llms_summary():
    summaries = agentdocs.page_summaries(DOCS)
    assert list(summaries) == EXPECTED_ORDER
    assert summaries["api"] == agentdocs.API_SUMMARY
    assert all(summaries[name] for name in EXPECTED_ORDER)


def test_home_page_describes_the_project_and_other_pages_keep_their_summary():
    summaries = agentdocs.page_summaries(DOCS)
    description = agentdocs._meta(DOCS)[1]
    home = agentdocs.page_description("index", summaries, description)
    assert home == agentdocs._sentence(description)
    assert home != summaries["index"] and "asteroids and comets" in home
    assert agentdocs.page_description("about", summaries, description) == summaries["about"]
    for name in summaries:
        text = agentdocs.page_description(name, summaries, description)
        assert text and not MARKUP.search(text), (name, text)
    assert "`" in summaries["cookbook/sensitivity"]  # llms.txt keeps its Markdown
    # A page with nothing of its own to say gets no description, not the project's.
    assert agentdocs.page_description("_modules/empyrean/api", summaries, description) == ""
    assert agentdocs.page_description("genindex", summaries, description, empyrean) == ""


def test_api_pages_describe_their_object_in_plain_text():
    summaries = agentdocs.page_summaries(DOCS)
    description = agentdocs._meta(DOCS)[1]
    seen = set()
    for name in ("empyrean.propagate", "empyrean.EphemerisConfig", "empyrean.DetermineResult"):
        text = agentdocs.page_description("_generated/" + name, summaries, description, empyrean)
        assert text == agentdocs.api_description(empyrean, name)
        assert text.startswith(name + ": ") and len(text) > len(name) + 12
        assert "`" not in text and ":func:" not in text and ":class:" not in text
        seen.add(text)
    assert len(seen) == 3 and agentdocs._sentence(description) not in seen
    assert agentdocs.api_description(empyrean, "empyrean.no_such_name") == ""
    assert agentdocs.api_description(empyrean, "other.propagate") == ""


MARKUP = re.compile(r":[A-Za-z][\w-]*:|\*|\\|::|`|\$|[,;:][.!?]$")


def test_every_api_page_description_is_plain_text_about_its_own_object():
    api_md = (DOCS / "api.md").read_text(encoding="utf-8")
    names = sorted(set(agentdocs._API_NAME_RE.findall(api_md)))
    assert len(names) > 100
    described = {}
    for name in names:
        text = agentdocs.api_description(empyrean, name)
        assert not MARKUP.search(text), (name, text)
        assert "->" not in text and "PEP 604" not in text, (name, text)
        if text:
            described.setdefault(text, []).append(name)
    assert all(len(v) == 1 for v in described.values()), described
    # Constants and type aliases report their type's docstring: no description.
    for name in ("empyrean.SENSITIVITY_ROW_RA", "empyrean.STAGE_PRIOR", "empyrean.SteeringLaw"):
        assert name in names and agentdocs.api_description(empyrean, name) == "", name


def test_plain_text_drops_math_emphasis_roles_and_rust_paths():
    plain = agentdocs._plain_text
    assert plain("Thrust along the velocity: :math:`\\hat{d} = \\hat{v}`.") == (
        "Thrust along the velocity."
    )
    assert plain("One row per **input** object, *always*.") == "One row per input object, always."
    assert plain("Fit-quality verdict: mirrors scott::od::Report.") == "Fit-quality verdict."
    assert plain("Config for :func:`empyrean.propagate` and ``x``.") == (
        "Config for empyrean.propagate and x."
    )
    assert plain("Area $A$ of the plate") == "Area of the plate."
    assert plain("Cost is $5 and $6 each.") == "Cost is $5 and $6 each."
    assert plain("Hello (see crate::a::B).") == "Hello (see B)."
    assert plain("See :ref:`the guide <guide>` and :func:`~empyrean.od.determine`.") == (
        "See the guide and determine."
    )


def test_a_wrapped_line_that_opens_with_a_role_stays_in_the_sentence():
    text = "Thrust arcs plus optional\n:math:`\\Delta v` targeting corrections.\n"
    assert agentdocs.first_sentence(text).endswith("targeting corrections.")
    assert agentdocs.first_sentence("Intro.\n\n:param x: the x.\n") == "Intro."
    assert agentdocs.api_description(empyrean, "empyrean.ThrustParams").endswith(
        "optional targeting corrections."
    )


def test_a_summary_that_introduces_code_ends_as_a_sentence():
    assert agentdocs.first_sentence("Run this:\n\n```python\nx = 1\n```\n") == "Run this."
    summaries = agentdocs.page_summaries(DOCS)
    assert not [k for k, v in summaries.items() if v.endswith(":")]


def _metatags(pagename, title, docstitle="empyrean 1.2.3"):
    """Run the html-page-context hook for one page and return the tags it adds."""
    app = SimpleNamespace(
        builder=SimpleNamespace(name="html"),
        srcdir=str(DOCS),
        env=SimpleNamespace(),
        config=SimpleNamespace(agentdocs_base_url=BASE),
    )
    context = {"title": title, "docstitle": docstitle}
    agentdocs._on_page_context(app, pagename, "page.html", context, None)
    return context.get("metatags", "")


def test_page_hook_writes_the_tags_each_kind_of_page_should_carry():
    description = agentdocs._sentence(agentdocs._meta(DOCS)[1])
    summaries = agentdocs.page_summaries(DOCS)

    home = _metatags("index", "Quickstart")
    assert 'property="og:title" content="empyrean 1.2.3 documentation: Quickstart"' in home
    assert '<meta name="description" content="' + description + '" />' in home
    assert '<link rel="canonical" href="' + BASE + '/" />' in home

    about = _metatags("about", "About <em>empyrean</em> &amp; more")
    assert 'property="og:title" content="About empyrean &amp; more"' in about
    assert "&amp;amp;" not in about and description not in about
    assert summaries["about"].split(":")[0] in about

    api = _metatags("_generated/empyrean.propagate", "empyrean.propagate")
    assert '<meta name="description" content="empyrean.propagate: ' in api

    source = _metatags("_modules/empyrean/api", "empyrean.api")
    assert 'rel="canonical"' in source and 'name="description"' not in source

    index_page = _metatags("genindex", "")
    assert 'rel="canonical"' in index_page and "og:title" not in index_page

    # The summaries are cached on the application, never on the pickled environment.
    app = SimpleNamespace(
        builder=SimpleNamespace(name="html"),
        srcdir=str(DOCS),
        env=SimpleNamespace(),
        config=SimpleNamespace(agentdocs_base_url=BASE),
    )
    agentdocs._on_page_context(app, "about", "page.html", {"title": "About"}, None)
    assert app._agentdocs_summaries == summaries and vars(app.env) == {}

    # With no site name the template writes the bare title, and so does the hook.
    assert 'property="og:title" content="Quickstart"' in _metatags("index", "Quickstart", "")
    assert _metatags("search", "Search") == '\n<meta name="robots" content="noindex" />'
    assert _metatags("404", "Page not found") == ""


def test_meta_tags_leave_out_an_empty_title_or_description():
    tags = agentdocs.meta_tags(BASE + "/genindex", "", "")
    assert '<link rel="canonical" href="' + BASE + '/genindex" />' in tags
    assert "description" not in tags and "og:title" not in tags
    assert 'property="og:url"' in tags


def test_home_page_title_leads_with_the_site_name():
    assert agentdocs.home_title("empyrean 1.2.3", "Quickstart") == (
        "empyrean 1.2.3 documentation: Quickstart"
    )
    assert agentdocs.home_title("", "") == "empyrean documentation"
    layout = (DOCS / "_templates" / "layout.html").read_text(encoding="utf-8")
    assert "{{ docstitle|e }} documentation: {{ title|striptags|e }}" in layout


def test_rendered_pagenames_skip_the_404_and_search_pages(tmp_path):
    for rel in ("index.html", "404.html", "search.html", "about.html", "cookbook/x.html"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<html></html>")
    assert agentdocs.rendered_pagenames(tmp_path) == ["about", "cookbook/x", "index"]


def test_robots_txt_names_the_sitemap_and_headers_noindex_every_pages_dev_host():
    robots = (DOCS / "robots.txt").read_text(encoding="utf-8")
    assert "Sitemap: " + BASE + "/sitemap.xml" in robots
    headers = (DOCS / "_headers").read_text(encoding="utf-8")
    rules = [ln for ln in headers.splitlines() if ln and not ln.startswith(("#", " "))]
    assert rules == ["https://:project.pages.dev/*", "https://:version.:project.pages.dev/*"]
    assert headers.count("X-Robots-Tag: noindex") == len(rules)
    assert "empyrean-dynamics.com" not in "\n".join(rules)
    assert "_headers" in (DOCS / "conf.py").read_text(encoding="utf-8")


# ── (h) install lines, plugin source, no em dashes ───────────────────


def test_llms_index_states_every_install_line_and_the_release_branch(tmp_path):
    agentdocs.write_llms(tmp_path, DOCS, empyrean, BASE, "9.9.9", "Test description.")
    llms = (tmp_path / "llms.txt").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for command in ("pip install empyrean", "cargo add empyrean", "cargo install empyrean-cli"):
        assert "`" + command + "`" in llms
        assert "`" + command + "`" in readme, "llms.txt must state what the README states"
    assert "empyrean/tree/release/plugins/empyrean/skills/empyrean" in llms
    assert "tree/main" not in llms
    skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert "tree/release/plugins/empyrean/skills/empyrean" in skill
    assert "tree/main" not in skill


def test_no_em_dash_in_generated_agent_facing_files(tmp_path):
    agentdocs.write_llms(tmp_path, DOCS, empyrean, BASE, "9.9.9", "Test description.")
    for name in ("llms.txt", "llms-full.txt"):
        assert EM_DASH not in (tmp_path / name).read_text(encoding="utf-8"), name
    for path in sorted(SKILL_DIR.rglob("*.md")):
        assert EM_DASH not in path.read_text(encoding="utf-8"), str(path.relative_to(REPO))


def test_no_em_dash_in_page_titles():
    for template in sorted((DOCS / "_templates").glob("*.html")):
        for title in re.findall(r"<title>(.*?)</title>", template.read_text("utf-8"), re.DOTALL):
            assert EM_DASH not in title and "&#8212;" not in title, template.name
    layout = (DOCS / "_templates" / "layout.html").read_text(encoding="utf-8")
    assert "htmltitle" in layout and "&#8212;" not in layout.split("#}", 1)[1]
    built = DOCS / "_build" / "html"
    for page in sorted(built.rglob("*.html")) if built.exists() else []:
        for title in re.findall(r"<title>(.*?)</title>", page.read_text("utf-8"), re.DOTALL):
            assert EM_DASH not in title and "&#8212;" not in title, str(page)


# ── (h) the plugin folder against the plugin directory's rules ───────────

PLUGIN_DIR = REPO / "plugins" / "empyrean"
# What the plugin directory accepts from a publisher that is not a verified
# organization: Markdown, text, JSON, YAML and images, a license and a
# .gitignore; nothing that starts with "#!"; text in UTF-8 without NUL bytes,
# at most 500 KiB together. The eval suite, which holds a script and a data
# file, lives beside the plugin in plugins/empyrean-evals for this reason.
DIRECTORY_TEXT = {".md", ".txt", ".json", ".yaml", ".yml"}
DIRECTORY_IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico"}
DIRECTORY_NAMES = {"LICENSE", ".gitignore"}


def _committed_plugin_files():
    """Return the plugin folder's files as git tracks them: what the directory reads."""
    listing = subprocess.run(
        ["git", "ls-files", "-s", "--", "plugins/empyrean"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    files = []
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        files.append((meta.split()[0], REPO / path))
    assert files, "git lists no files under plugins/empyrean"
    return files


def _png_size(data):
    """Return ``(width, height)`` from a PNG's IHDR chunk."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", "not a PNG"
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_plugin_folder_holds_only_what_the_plugin_directory_accepts():
    text_bytes = 0
    for mode, path in _committed_plugin_files():
        rel = path.relative_to(PLUGIN_DIR).as_posix()
        assert mode != "120000", "symbolic link: " + rel
        suffix = path.suffix.lower()
        if suffix in DIRECTORY_IMAGES:
            continue
        assert suffix in DIRECTORY_TEXT or path.name in DIRECTORY_NAMES, "file type: " + rel
        data = path.read_bytes()
        assert not data.startswith(b"#!"), "starts with #!: " + rel
        assert b"\x00" not in data, "NUL byte: " + rel
        data.decode("utf-8")
        text_bytes += len(data)
    assert text_bytes <= 500 * 1024, text_bytes


def test_plugin_icon_is_a_square_png_the_directory_accepts():
    manifest = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    icon = (PLUGIN_DIR / manifest["icon"]).resolve()
    assert icon.is_file() and PLUGIN_DIR.resolve() in icon.parents
    data = icon.read_bytes()
    width, height = _png_size(data)
    assert width == height and 512 <= width <= 2048, (width, height)
    assert len(data) < 2 * 1024 * 1024


def test_eval_suite_runner_assembles_the_plugin_with_the_suite():
    suite = REPO / "plugins" / "empyrean-evals"
    runner = (suite / "run.sh").read_text("utf-8")
    assert 'plugin="$(cd "$suite/../empyrean" && pwd)"' in runner
    assert 'mkdir "$work/empyrean/evals"' in runner
    assert 'claude plugin eval "$work/empyrean"' in runner
    cases = sorted(p.parent.name for p in suite.glob("*/prompt.md"))
    assert len(cases) == 10 and not (PLUGIN_DIR / "evals").exists(), cases


def test_context7_rules_fit_its_documented_limits():
    """Context7 takes at most 50 rules of at most 255 characters each, and drops
    a longer rule without a word: on 2026-12-12 it served the five rules of 209
    characters or fewer and none of the three of 325 or more."""
    rules = json.loads((REPO / "context7.json").read_text("utf-8"))["rules"]
    assert 0 < len(rules) <= 50
    too_long = [(len(rule), rule[:60]) for rule in rules if len(rule) > 255]
    assert not too_long, too_long


def test_the_guidance_states_the_real_default_uncertainty_method():
    """What agents are told a call does without ``uncertainty_method`` is what it does."""
    default = empyrean.PropagationConfig().uncertainty_method
    assert default is empyrean.UncertaintyMethod.FIRST_ORDER
    rules = " ".join(json.loads((REPO / "context7.json").read_text("utf-8"))["rules"])
    skill = (REPO / "plugins/empyrean/skills/empyrean/SKILL.md").read_text("utf-8")
    for text in (rules, skill):
        assert "propagated to first order unless" in " ".join(text.split()).replace("`", "")
        assert "automatic choice" not in text

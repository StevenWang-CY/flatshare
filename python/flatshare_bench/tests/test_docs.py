"""The repository's documents: every link resolves, the figures and the tables are what the records give, and one version
is named everywhere."""

from __future__ import annotations

import os
import re
import tomllib
import unicodedata
from datetime import datetime
from functools import cache
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

from flatshare_bench.figures.__main__ import draw
from flatshare_bench.figures.tables import SHOWN

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs"
SKIP = {".git", ".venv", ".pytest_cache", ".ruff_cache", "build", "node_modules", "target"}
MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def slug(text: str) -> str:
    """GitHub's heading ID, from the rendered text."""
    kept = (c for c in text.strip().lower() if c in " -_" or unicodedata.category(c)[0] in "LNM")
    return "".join(kept).replace(" ", "-")


class Fragment(HTMLParser):
    """The links, images, explicit anchors and visible text of one Markdown block."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: list[str] = []
        self.anchors: set[str] = set()
        self.text: list[str] = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if value and (key == "id" or (tag == "a" and key == "name")):
                self.anchors.add(value)
            elif value and key in ("src", "href", "srcset"):
                self.targets.append(value)


@cache
def scan(path: Path) -> tuple[set[str], list[tuple[int, str]]]:
    """A document's anchors, and its targets with their lines."""
    headings: set[str] = set()
    anchors: set[str] = set()
    targets: list[tuple[int, str]] = []
    line = 0
    tokens = MARKDOWN.parse(path.read_text())
    for before, token in zip([None, *tokens], tokens, strict=False):
        if token.map:
            line = token.map[0] + 1
        if token.type == "inline":
            html = MARKDOWN.renderer.renderInline(token.children or [], MARKDOWN.options, {})
        elif token.type == "html_block":
            html = token.content
        else:
            continue
        fragment = Fragment()
        fragment.feed(html)
        fragment.close()
        if before is not None and before.type == "heading_open":
            base = anchor = slug("".join(fragment.text))
            n = 0
            while anchor in headings:
                n += 1
                anchor = f"{base}-{n}"
            headings.add(anchor)
        anchors |= fragment.anchors
        targets += [(line, target) for target in fragment.targets]
    return headings | anchors, targets


def broken(path: Path) -> list[str]:
    found = []
    for line, target in scan(path)[1]:
        url = urlsplit(target)
        if url.scheme or url.netloc:
            continue
        file, anchor = unquote(url.path), unquote(url.fragment)
        dest = (path.parent / file).resolve() if file else path
        if not dest.exists():
            found.append(f"{line}: {target}: no such path")
        elif anchor and dest.suffix == ".md" and anchor not in scan(dest)[0]:
            found.append(f"{line}: {target}: no such anchor")
    return found


def documents() -> list[Path]:
    found = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        found += [Path(root) / name for name in sorted(files) if name.endswith(".md")]
    return found


@pytest.mark.parametrize("path", documents(), ids=lambda path: path.relative_to(REPO).as_posix())
def test_every_link_resolves(path: Path) -> None:
    assert not broken(path)


def test_a_missing_file_anchor_or_image_is_found(tmp_path: Path) -> None:
    (tmp_path / "other.md").write_text("# Other\n\n## A section, in µs: `code` and *more*\n")
    page = tmp_path / "page.md"
    page.write_text(
        "# Page\n\n[ok](other.md#a-section-in-µs-code-and-more) [self](#page) [dir](.)\n\n"
        "[file](missing.md) [anchor](other.md#nowhere)\n\n"
        '<img src="figures/none.svg">\n\n```\n[in code](missing.md)\n```\n'
    )
    assert broken(page) == [
        "5: missing.md: no such path",
        "5: other.md#nowhere: no such anchor",
        "7: figures/none.svg: no such path",
    ]


def test_the_figures_are_what_the_records_draw(tmp_path: Path) -> None:
    """``make figures`` changes nothing, and every figure drawn is shown in a document, with its description."""
    drawn = draw(tmp_path)
    for path in drawn:
        committed = DOCS / path.relative_to(tmp_path)
        assert path.read_text() == committed.read_text(), f"{committed.name}: run make figures"
        said = re.search(r"<desc[^>]*>(.*?)</desc>", path.read_text(), re.S)
        for page in [REPO / "README.md", *DOCS.glob("*.md")]:
            for alt in re.findall(rf'src="[^"]*/{path.name}"[^>]* alt="([^"]*)"', page.read_text()):
                assert not said or alt == unescape(said[1]), f"{page.name}: {path.name}"
    figures = {path.name for path in drawn if path.parent.name == "figures"}
    assert figures == {path.name for path in (DOCS / "figures").glob("*.svg")}
    pages = "\n".join(path.read_text() for path in [REPO / "README.md", *DOCS.glob("*.md")])
    assert not {name for name in figures if name not in pages}


def test_every_line_of_code_fits_the_page() -> None:
    """A code block of a hundred characters is as wide as a page on GitHub. The records keep the lines that ran."""
    wide = []
    for path in documents():
        if not path.is_relative_to(REPO / "benchmarks" / "results"):
            for block in re.findall(r"^```.*?^```", path.read_text(), re.M | re.S):
                wide += [f"{path.name}: {line}" for line in block.splitlines() if len(line) > 100]
    assert wide == []


@pytest.mark.parametrize(
    ("table", "pages"), SHOWN.items(), ids=lambda value: getattr(value, "__name__", "")
)
def test_the_tables_are_what_the_records_give(table, pages) -> None:
    """The documents hold what ``make tables`` prints."""
    for page in pages:
        assert table() in (REPO / page).read_text(), page


def test_one_version_is_named_everywhere() -> None:
    [version, day] = re.search(
        r"^## \[v([\d.]+)\]\([^)]*\) \((\d{4}-\d{2}-\d{2})\)",
        (REPO / "CHANGELOG.md").read_text(),
        re.M,
    ).groups()  # the newest release
    full = version if version.count(".") == 2 else f"{version}.0"
    citation = (REPO / "CITATION.cff").read_text()
    assert re.findall(r"^version: (.+)$", citation, re.M) == [full]
    assert re.findall(r"^date-released: (.+)$", citation, re.M) == [day]
    assert re.findall(r"^  version: \"(.+)\"$", citation, re.M) == [version]
    assert f"/blob/v{version}/docs/REPORT.md" in citation
    assert f"  version = {{{full}}},\n" in (REPO / "README.md").read_text()
    [reported, date] = re.search(
        r"Technical report, version ([\d.]+) · (\d+ \w+ \d{4}) ·", (DOCS / "REPORT.md").read_text()
    ).groups()
    assert (reported, datetime.strptime(date, "%d %B %Y").date().isoformat()) == (version, day)
    packages = {
        path.parent.name: tomllib.loads(path.read_text())["project"]["version"]
        for path in (REPO / "python").glob("*/pyproject.toml")
    }
    packages["crates"] = tomllib.loads((REPO / "Cargo.toml").read_text())["workspace"]["package"][
        "version"
    ]
    assert packages == dict.fromkeys(packages, full)


def test_each_pin_with_an_advisory_is_the_pin_of_the_files_it_names() -> None:
    """A release that moves a pin moves its entry in SECURITY.md."""
    section = (REPO / "SECURITY.md").read_text().split("### Advisories the pins carry", 1)[1]
    entries = re.findall(r"^- \*\*`([\w.-]+==[^`]+)`\*\*(.*?)(?=^- |^\S|\Z)", section, re.M | re.S)
    assert entries
    for pin, text in entries:
        files = re.findall(r"`((?:deploy|python)/[^`]+\.txt)`", text)
        assert files, pin
        for file in files:
            assert pin in (REPO / file).read_text().splitlines(), (pin, file)

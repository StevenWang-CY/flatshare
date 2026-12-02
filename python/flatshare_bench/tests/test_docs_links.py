"""Resolve repository links and fragments in rendered Markdown, including raw HTML pictures."""

from __future__ import annotations

import os
import unicodedata
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

REPO = Path(__file__).resolve().parents[3]
SKIP = {".git", ".venv", ".pytest_cache", ".ruff_cache", "build", "node_modules", "target"}
MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def slug(text: str) -> str:
    """GitHub's heading ID, from the rendered text."""
    kept = (c for c in text.strip().lower() if c in " -_" or unicodedata.category(c)[0] in "LNM")
    return "".join(kept).replace(" ", "-")


class Fragment(HTMLParser):
    """Links, images, explicit anchors and visible text from one Markdown block."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: list[tuple[int, str]] = []
        self.anchors: set[str] = set()
        self.text: list[str] = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line, _ = self.getpos()
        for key, value in attrs:
            if not value:
                continue
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)
            elif key in ("src", "href"):
                self.targets.append((line, value))
            elif key == "srcset":
                # A candidate URL ends at whitespace. A trailing comma separates candidates
                # without a width or density descriptor. Commas inside URLs are literal.
                while candidates := value.lstrip(" \t\r\n\f,"):
                    fields = candidates.split(maxsplit=1)
                    url, value = fields[0], fields[1] if len(fields) > 1 else ""
                    self.targets.append((line, url.rstrip(",")))
                    if not url.endswith(","):
                        _, _, value = value.partition(",")


@cache
def scan(path: Path) -> tuple[set[str], list[tuple[int, str]]]:
    headings: set[str] = set()
    anchors: set[str] = set()
    targets: list[tuple[int, str]] = []
    tokens = MARKDOWN.parse(path.read_text())
    line = 0
    for i, token in enumerate(tokens):
        if token.map:
            line = token.map[0]
        if token.type == "inline":
            html = MARKDOWN.renderer.renderInline(token.children or [], MARKDOWN.options, {})
        elif token.type == "html_block":
            html = token.content
        else:
            continue
        fragment = Fragment()
        fragment.feed(html)
        fragment.close()
        if i and tokens[i - 1].type == "heading_open":
            base = slug("".join(fragment.text))
            anchor = base
            n = 0
            while anchor in headings:
                n += 1
                anchor = f"{base}-{n}"
            headings.add(anchor)
        anchors.update(fragment.anchors)
        targets.extend((line + offset, value) for offset, value in fragment.targets)
    return headings | anchors, targets


def broken(path: Path) -> list[str]:
    found = []
    for line, target in scan(path)[1]:
        url = urlsplit(target)
        if url.scheme or url.netloc:
            continue
        file, anchor = unquote(url.path), unquote(url.fragment)
        if file.startswith("/"):
            dest = REPO / file.lstrip("/")
        else:
            dest = (path.parent / file).resolve() if file else path
        if not dest.exists():
            found.append(f"{line}: {target}: no such path")
        elif anchor and dest.suffix.lower() == ".md" and anchor not in scan(dest)[0]:
            found.append(f"{line}: {target}: no such anchor")
    return found


def documents(top: Path = REPO) -> list[Path]:
    """Every Markdown file under top, the repository by default, but those in SKIP's directories."""
    found = []
    for root, dirs, files in os.walk(top):
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        found += [Path(root) / name for name in sorted(files) if name.endswith(".md")]
    return found


@pytest.mark.parametrize("path", documents(), ids=lambda path: path.relative_to(REPO).as_posix())
def test_every_relative_link_resolves(path: Path) -> None:
    assert not broken(path)


def test_a_missing_file_anchor_or_image_fails_and_code_is_no_link(tmp_path: Path) -> None:
    # The negative control: each kind of broken target is found, and a link inside code is not one.
    (tmp_path / "other.md").write_text("# Other\n\n## A section, in µs: `code` and *more*\n")
    good = tmp_path / "good.md"
    good.write_text(
        "# Good\n\n[ok](other.md#a-section-in-µs-code-and-more) [self](#good) [dir](.)\n"
    )
    assert broken(good) == []
    bad = tmp_path / "bad.md"
    bad.write_text(
        "# Bad\n\n[file](missing.md) [anchor](other.md#nowhere)\n\n"
        '<img src="figures/none.svg">\n\n```\n[in code](missing.md)\n```\n`[inline](missing.md)`\n'
    )
    assert broken(bad) == [
        "3: missing.md: no such path",
        "3: other.md#nowhere: no such anchor",
        "5: figures/none.svg: no such path",
    ]


def test_heading_ids_use_rendered_text_and_disambiguate_collisions(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# [Report §6.10](.): the `make-room` variant\n\n"
        "## Files\n## Files-1\n## Files\n\n```\n## Files\n```\n\n<a id='kept'></a>\n"
    )
    assert scan(doc)[0] == {
        "report-610-the-make-room-variant",
        "files",
        "files-1",
        "files-2",
        "kept",
    }


def test_wrapped_links_references_and_picture_sources(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "[a wrapped\nlabel](absent.md)\n\n[reference][id]\n\n[id]: second.md\n\n"
        '<picture><source srcset="data:image/png;base64,AAAA 1x, missing.png 2x"></picture>\n\n'
        "[`file`](escaped%23name.md?view=1#section)\n"
    )
    (tmp_path / "escaped#name.md").write_text("Section\n=======\n")
    assert broken(doc) == [
        "1: absent.md: no such path",
        "4: second.md: no such path",
        "8: missing.png: no such path",
    ]

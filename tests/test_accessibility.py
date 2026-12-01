"""WCAG 2.2 AA structural accessibility tests for web/index.html."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path


class _AccessibilityParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.html_lang: str | None = None
        self.landmarks: set[str] = set()
        self.headings: list[int] = []
        self.skip_links: list[str] = []
        self.labels_for: set[str] = set()
        self.inputs: list[dict[str, str]] = []
        self.has_aria_live_polite = False
        self.has_role_alert = False
        self.tables: list[dict[str, bool]] = []
        self.has_video_captions = False
        self.positive_tabindex_found = False
        self._current_table: dict[str, bool] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        if tag == "html":
            self.html_lang = attr_map.get("lang")
        if tag in {"header", "nav", "main", "footer"}:
            self.landmarks.add(tag)
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.headings.append(int(tag[1]))
        if tag == "a" and "skip-link" in attr_map.get("class", ""):
            self.skip_links.append(attr_map.get("href", ""))
        if tag == "label" and "for" in attr_map:
            self.labels_for.add(attr_map["for"])
        if tag == "input":
            self.inputs.append(attr_map)
        if attr_map.get("aria-live") == "polite":
            self.has_aria_live_polite = True
        if attr_map.get("role") == "alert":
            self.has_role_alert = True
        if "tabindex" in attr_map:
            try:
                if int(attr_map["tabindex"]) > 0:
                    self.positive_tabindex_found = True
            except ValueError:
                pass
        if tag == "table":
            self._current_table = {"caption": False, "th_scope": False}
        if self._current_table is not None:
            if tag == "caption":
                self._current_table["caption"] = True
            if tag == "th" and attr_map.get("scope") in {"col", "row"}:
                self._current_table["th_scope"] = True
        if tag == "track" and attr_map.get("kind") == "captions":
            self.has_video_captions = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._current_table is not None:
            self.tables.append(self._current_table)
            self._current_table = None


def test_index_html_wcag_structure() -> None:
    """Verify semantic landmarks, lang, headings, skip link, labels, live regions, tables."""
    html_text = Path("web/index.html").read_text(encoding="utf-8")
    parser = _AccessibilityParser()
    parser.feed(html_text)

    assert parser.html_lang == "en"
    assert {"header", "nav", "main", "footer"}.issubset(parser.landmarks)
    assert parser.headings.count(1) == 1
    assert "#main-content" in parser.skip_links
    assert parser.has_aria_live_polite is True
    assert parser.has_role_alert is True
    assert parser.has_video_captions is True
    assert parser.positive_tabindex_found is False

    # Verify ordered headings (never jump down by more than 1 level)
    for prev, curr in zip(parser.headings, parser.headings[1:], strict=False):
        assert curr - prev <= 1

    # Verify every input has a matching <label for=...> and aria-describedby
    assert len(parser.inputs) >= 5
    for inp in parser.inputs:
        inp_id = inp.get("id", "")
        assert inp_id in parser.labels_for
        assert "aria-describedby" in inp

    # Verify tables have captions and <th scope>
    assert len(parser.tables) == 2
    for tbl in parser.tables:
        assert tbl["caption"] is True
        assert tbl["th_scope"] is True

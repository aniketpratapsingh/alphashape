#!/usr/bin/env python3
"""Check the links of a built documentation site (default: ./site).

MkDocs in strict mode already fails the build for a broken link between pages and for a missing
anchor. This check runs over the generated HTML, so it also covers links written as raw HTML
and images, and it proves every local file a page points at exists in the output. External
(http/https/mailto) links are listed but not fetched: CI must not depend on other sites.

    python3 -I tools/docs/check_links.py [site_dir]

Exit 0 when clean, 1 when a link is broken. Standard library only.
"""

import html.parser
import json
import pathlib
import sys
import urllib.parse


class Collector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.description = ""
        self.h1 = 0
        self.images_without_alt = []
        self.json_ld = []
        self.summaries = []
        self._capture = None

    def handle_data(self, data):
        if self._capture is not None:
            self._capture.append(data)

    def handle_endtag(self, tag):
        if self._capture is not None and tag in ("script", "summary"):
            text = "".join(self._capture).strip()
            (self.json_ld if tag == "script" else self.summaries).append(text)
            self._capture = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "meta" and attributes.get("name") == "description":
            self.description = attributes.get("content") or ""
        if tag == "h1":
            self.h1 += 1
        if tag == "img" and "alt" not in attributes:
            self.images_without_alt.append(attributes.get("src", "?"))
        if tag == "script" and attributes.get("type") == "application/ld+json":
            self._capture = []
        if tag == "summary":
            self._capture = []
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if tag == "a" and "name" in attributes:
            self.ids.add(attributes["name"])
        for key in ("href", "src"):
            if key in attributes and attributes[key] and tag != "link":
                self.links.append(attributes[key])
        if tag == "link" and attributes.get("rel") in ("stylesheet", "icon", "shortcut icon"):
            self.links.append(attributes.get("href", ""))


def parse(path):
    collector = Collector()
    collector.feed(path.read_text(encoding="utf-8", errors="replace"))
    return collector


def check_search_metadata(site, pages):
    """Problems with the search-engine and AI-tool metadata of the built site."""
    problems = []
    for name in ("robots.txt", "sitemap.xml", "llms.txt", "llms-full.txt"):
        if not (site / name).is_file():
            problems.append((site / name, "-", "file is missing from the site root"))
    for page, info in pages.items():
        if not info.description.strip():
            problems.append((page, "-", "no <meta name=description>"))
        for src in info.images_without_alt:
            problems.append((page, src, "image without an alt attribute"))
    home = pages.get(site / "index.html")
    if home is None:
        return problems + [(site / "index.html", "-", "no landing page")]
    if home.h1 != 1:
        problems.append((site / "index.html", "-", f"landing page has {home.h1} <h1> elements, expected 1"))
    documents = []
    for text in home.json_ld:
        try:
            documents.append(json.loads(text))
        except ValueError as error:
            problems.append((site / "index.html", "-", f"invalid JSON-LD: {error}"))
    kinds = {d.get("@type"): d for d in documents}
    for kind in ("SoftwareApplication", "FAQPage"):
        if kind not in kinds:
            problems.append((site / "index.html", "-", f"no {kind} JSON-LD"))
    if "FAQPage" in kinds:
        asked = [q["name"] for q in kinds["FAQPage"]["mainEntity"]]
        if asked != home.summaries or not asked:
            problems.append((site / "index.html", "-", "FAQ JSON-LD does not match the visible FAQ"))
    return problems


def main():
    site = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "site").resolve()
    if not site.is_dir():
        print(f"no such directory: {site}")
        return 1
    # 404.html is served from any depth, so it carries site-rooted links by design.
    pages = {p: parse(p) for p in site.rglob("*.html") if p.name != "404.html"}
    problems = []
    external = 0
    for page, info in pages.items():
        for link in info.links:
            parts = urllib.parse.urlsplit(link)
            if parts.scheme in ("http", "https", "mailto", "data", "tel") or link.startswith("//"):
                external += 1
                continue
            if parts.scheme:
                continue
            path = urllib.parse.unquote(parts.path)
            if not path:
                target = page
            else:
                target = (page.parent / path).resolve() if not path.startswith("/") else None
                if target is None:
                    problems.append((page, link, "absolute path; use a relative link"))
                    continue
                if target.is_dir():
                    target = target / "index.html"
            if not target.is_file():
                problems.append((page, link, "target does not exist"))
                continue
            if parts.fragment and target.suffix == ".html":
                known = pages.get(target) or parse(target)
                if urllib.parse.unquote(parts.fragment) not in known.ids:
                    problems.append((page, link, "anchor not found"))
    problems += check_search_metadata(site, pages)
    for page, link, why in problems:
        print(f"{page.relative_to(site)}: {link}: {why}")
    print(f"checked {len(pages)} pages, {external} external link(s) not fetched, "
          f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

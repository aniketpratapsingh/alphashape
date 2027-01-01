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
import pathlib
import sys
import urllib.parse


class Collector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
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
    for page, link, why in problems:
        print(f"{page.relative_to(site)}: {link}: {why}")
    print(f"checked {len(pages)} pages, {external} external link(s) not fetched, "
          f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

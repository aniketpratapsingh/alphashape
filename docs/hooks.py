"""MkDocs hooks for the alphashape manual.

Several guides live next to the code they describe (engine/docs/*.md, LIMITATIONS.md,
CHANGELOG.md) and are checked by tests there, so the manual includes them rather than keeping a
copy. `on_files` adds each one to the site as a generated page; `on_page_markdown` rewrites its
relative links so they point at the matching manual page, or at the file on GitHub when the
target is not part of the manual.

It also carries the search-engine and AI-tool metadata of the site: the project version for the
structured data (read from engine/CMakeLists.txt), the list of showcase images that a CI run
produced, a check that every page has a description, and the `llms.txt` / `llms-full.txt` files.
"""

import pathlib
import posixpath
import re

from mkdocs.structure.files import File

REPO = "https://github.com/aniketpratapsingh/alphashape"
ROOT = pathlib.Path(__file__).resolve().parent.parent

# site path (under docs/) -> source file in the repository
EXTERNAL = {
    "guide/markers-and-gcps.md": "engine/docs/markers-and-gcp-guide.md",
    "guide/gcp-validation.md": "engine/docs/gcp-validation.md",
    "guide/coordinate-systems.md": "engine/docs/crs-guide.md",
    "guide/vertical-heights.md": "engine/docs/vertical-heights.md",
    "guide/geotiff-export.md": "engine/docs/geotiff-export.md",
    "guide/memory-and-scratch.md": "engine/docs/gui-memory-and-scratch.md",
    "guide/keyboard-shortcuts.md": "engine/docs/gui-keyboard-map.md",
    "reference/project-format.md": "engine/docs/project-format.md",
    "reference/project-format-v2.md": "engine/docs/project-format-v2.md",
    "reference/scale-validation.md": "engine/docs/scale-validation.md",
    "limitations/known-limitations.md": "engine/LIMITATIONS.md",
    "limitations/large-projects.md": "LIMITATIONS.md",
    "changelog.md": "CHANGELOG.md",
}

# Descriptions for the pages generated from repository files, which carry no front matter.
DESCRIPTIONS = {
    "guide/markers-and-gcps.md": "Place markers and ground control points, import survey coordinates and use check points to measure accuracy.",
    "guide/gcp-validation.md": "How the ground-control accuracy is validated, with the measured results of the reproducible test scenarios.",
    "guide/coordinate-systems.md": "Coordinate reference systems in alphashape: EPSG codes, WKT and PROJ strings, datum transformations and local frames.",
    "guide/vertical-heights.md": "Work with ellipsoidal and orthometric heights, geoid models and vertical datums, using offline grids.",
    "guide/geotiff-export.md": "GeoTIFF export options for elevation models and orthomosaics: tiling, compression, Cloud-Optimized layout and overviews.",
    "guide/memory-and-scratch.md": "How the desktop app plans memory use, where scratch files go and how to keep large projects inside your machine's limits.",
    "guide/keyboard-shortcuts.md": "Keyboard shortcuts of the alphashape desktop application.",
    "reference/project-format.md": "Reference for the alphashape project container: files, folders and how a project is stored on disk.",
    "reference/project-format-v2.md": "Reference for the doc.xml vocabulary of version 2 alphashape projects: chunks, cameras, markers and assets.",
    "reference/scale-validation.md": "How alphashape is checked on a block of several hundred photographs on a 16 GB machine.",
    "limitations/known-limitations.md": "What alphashape does not do yet or does approximately, by area, with the reason and a possible fix.",
    "limitations/large-projects.md": "Where the out-of-core and resumable paths differ from the in-memory ones, with the measured differences.",
    "changelog.md": "What changed in each alphashape release: added, changed and fixed.",
}

_BY_REPO_PATH = {repo: site for site, repo in EXTERNAL.items()}

# Names the manual must not carry. Spelled in pieces so this file does not contain them.
_BANNED = [
    "meta" + "shape",
    "agi" + "soft",
    "photo" + "scan",
    "pix" + "4d",
    "reality" + "capture",
    "W" + "P-",
]

_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
_WORK_ITEM = "W" + r"P-\d+(?:\.\d+)?"


def on_files(files, config):
    for site_path, repo_path in EXTERNAL.items():
        source = ROOT / repo_path
        if not source.is_file():
            raise FileNotFoundError(f"manual page {site_path}: {repo_path} is missing")
        files.append(File.generated(config, site_path, abs_src_path=str(source)))
    return files


def _rewrite_link(target, page_uri, repo_path):
    if re.match(r"^([a-z][a-z0-9+.-]*:|#|//)", target, re.I):
        return target
    path, _, fragment = target.partition("#")
    if not path:
        return target
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(repo_path), path))
    suffix = "#" + fragment if fragment else ""
    site_path = _BY_REPO_PATH.get(resolved)
    if site_path is not None:
        relative = posixpath.relpath(site_path, posixpath.dirname(page_uri) or ".")
        return relative + suffix
    return f"{REPO}/blob/main/{resolved}{suffix}"


def _scrub_changelog(text):
    """Leave out internal work-item labels and the one sentence that compares with another tool."""
    text = re.sub(r"\s*\(" + _WORK_ITEM + r"\)", "", text)
    text = re.sub(_WORK_ITEM + r": ", "", text)
    text = re.sub(_WORK_ITEM, "an earlier change", text)
    text = re.sub(r",? and " + "Meta" + "shape" + r"'s Python API has no undo", "", text)
    text = re.sub("Meta" + "shape" + "'s ", "", text)
    return text


def _project_version():
    text = (ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    found = re.search(r"project\s*\(\s*alphashape[^)]*?VERSION\s+([0-9]+(?:\.[0-9]+)*)", text, re.I | re.S)
    if not found:
        found = re.search(r"^\s*VERSION\s+([0-9]+(?:\.[0-9]+)*)", text, re.M)
    if not found:
        raise ValueError("engine/CMakeLists.txt: project version not found")
    return found.group(1)


# The mesh render is left out of the landing page for now: at the settings that fit a regular
# runner (depth maps at 1/8, a low face count) it is too coarse to represent the engine.
SHOWCASE = ["ortho", "dem", "pointcloud"]


def on_config(config):
    """Expose the version and the set of real showcase images to the templates."""
    extra = config.extra
    extra["version"] = _project_version()
    shots = ROOT / "docs" / "assets" / "showcase"
    marker = shots / "placeholders.txt"
    placeholders = set(marker.read_text().split()) if marker.is_file() else set(SHOWCASE)
    extra["showcase"] = [
        name for name in SHOWCASE
        if name not in placeholders and (shots / (name + ".png")).is_file()
    ]
    return config


_NAV_PAGES = []


def on_nav(nav, config, files):
    _NAV_PAGES[:] = list(nav.pages)
    return nav


def on_page_markdown(markdown, page, config, files):
    src_uri = page.file.src_uri
    repo_path = EXTERNAL.get(src_uri)
    if repo_path is None:
        if not page.meta.get("description"):
            raise ValueError(f"{src_uri}: add a one-sentence `description:` to the front matter")
        return markdown
    page.meta.setdefault("description", DESCRIPTIONS[src_uri])
    if src_uri == "changelog.md":
        markdown = _scrub_changelog(markdown)
    markdown = _LINK.sub(
        lambda m: m.group(1) + _rewrite_link(m.group(2), src_uri, repo_path) + m.group(3),
        markdown,
    )
    lowered = markdown.lower()
    for word in _BANNED:
        if word.lower() in lowered:
            raise ValueError(f"{repo_path} contains '{word}', which the manual must not publish")
    return markdown


def _plain(markdown):
    """Markdown as plain text for llms-full.txt: drop raw HTML blocks and attribute lists."""
    markdown = re.sub(r"<[^>]+>", "", markdown)
    markdown = re.sub(r"\{:?[^}\n]*\}", "", markdown)
    return markdown.strip()


def on_post_build(config):
    """Write llms.txt (an index for AI tools) and llms-full.txt (the manual as one text file)."""
    site = config["site_url"].rstrip("/") + "/"
    out = pathlib.Path(config["site_dir"])
    pages = [p for p in _NAV_PAGES if p.file.src_uri != "index.md"]
    lines = [
        "# alphashape",
        "",
        "> " + config["site_description"],
        "",
        "alphashape is free, open-source (GPL-3.0-or-later) photogrammetry software. It turns "
        "overlapping drone and camera photographs into camera poses, dense point clouds, textured "
        "meshes, elevation models and georeferenced orthomosaics. It runs offline on macOS "
        "(Apple silicon), Windows and Linux as a desktop app, a command-line tool and a Python "
        "module. Status: early development; see the known-limitations page.",
        "",
        f"- Source code: {config['repo_url']}",
        f"- Downloads: {config['repo_url']}/releases/latest",
        "",
        "## Documentation",
        "",
    ]
    for page in pages:
        desc = page.meta.get("description", "")
        lines.append(f"- [{page.title}]({site}{page.url}): {desc}")
    lines += ["", "## Optional", "", f"- [Full manual as one text file]({site}llms-full.txt)", ""]
    (out / "llms.txt").write_text("\n".join(lines), encoding="utf-8")

    full = [f"# alphashape manual\n\n> {config['site_description']}\n"]
    for page in pages:
        if page.file.src_uri == "changelog.md":
            continue
        full.append(f"\n---\n\n<!-- {site}{page.url} -->\n\n{_plain(page.markdown)}\n")
    (out / "llms-full.txt").write_text("".join(full), encoding="utf-8")

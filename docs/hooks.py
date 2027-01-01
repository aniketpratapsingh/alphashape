"""MkDocs hooks for the alphashape manual.

Several guides live next to the code they describe (engine/docs/*.md, LIMITATIONS.md,
CHANGELOG.md) and are checked by tests there, so the manual includes them rather than keeping a
copy. `on_files` adds each one to the site as a generated page; `on_page_markdown` rewrites its
relative links so they point at the matching manual page, or at the file on GitHub when the
target is not part of the manual.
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


def on_page_markdown(markdown, page, config, files):
    src_uri = page.file.src_uri
    repo_path = EXTERNAL.get(src_uri)
    if repo_path is None:
        return markdown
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

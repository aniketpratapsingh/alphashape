Added

- **User manual and landing page.** A documentation site built with MkDocs and the Material
  theme (`mkdocs.yml`, `docs/`, pinned in `docs/requirements.txt`) and published to GitHub
  Pages by the new `docs.yml` workflow: installing on each operating system, a first project in
  the app and on the command line, one page per processing stage, the command-line and Python
  references, and the existing engine guides, limitations and changelog. Its screenshots are
  rendered in CI by the new opt-in `DocsScreenshots` GUI test (it does nothing unless
  `ALPHASHAPE_DOCS_SCREENSHOT_DIR` is set). `release.yml` and `preview.yml` now wait for a strict
  manual build and link check (`docs-build.yml`) before publishing.

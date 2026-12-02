Changed

- **Changelog fragments.** Pull requests now add a file under `changelog.d/`
  instead of editing `CHANGELOG.md`; `tools/release/assemble_changelog.py` folds
  them into `## [Unreleased]` at release time, so open PRs no longer conflict on
  the changelog.

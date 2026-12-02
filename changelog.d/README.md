# Changelog fragments

Every pull request that changes behaviour adds **one** file here instead of editing
`CHANGELOG.md`. Two PRs then never conflict over the changelog.

- File name: `changelog.d/<short-slug>.md` (lowercase, dashes; unique per PR).
- First line: the section, exactly one of `Added`, `Changed`, `Fixed`, `Removed`,
  `Security`, `Deprecated` ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/)).
- The rest: the markdown bullet(s), exactly as they should appear in `CHANGELOG.md`
  (wrapped at about 80 columns, continuation lines indented two spaces).

Example, `changelog.d/convert-images-alpha.md`:

    Fixed

    - **ConvertImages: alpha channel.** The mask was dropped when saving `png`.

Do not edit `CHANGELOG.md` directly. At release time the maintainer runs
`python3 -I tools/release/assemble_changelog.py`, which folds the fragments into
`## [Unreleased]` (sorted by file name), deletes them, and leaves this README.
`--check` validates fragments (CI runs it); `--dry-run` prints the result.

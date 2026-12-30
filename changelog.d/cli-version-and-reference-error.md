Added

- **`alphashape-cli --version` / `-V` and `alphashape.__version__`.** The CLI prints
  `alphashape-cli <version>` and exits 0 (it used to print the usage text and
  exit 64); the Python module exposes the same string as `alphashape.__version__`
  (equal to `alphashape.app.version`).

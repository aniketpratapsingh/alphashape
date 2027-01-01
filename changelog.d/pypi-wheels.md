Added

- **Python wheels on PyPI.** `pip install alphashape-photogrammetry` installs the
  `alphashape` module (import name unchanged) as a prebuilt wheel for CPython
  3.10 to 3.13 on Linux x86-64, macOS arm64 and Windows x86-64, with its native
  libraries and PROJ's database bundled. The wheels run every task on the CPU.
  They are built and published by a new opt-in workflow, `wheels.yml`; the
  release downloads are unchanged.

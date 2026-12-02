Added

- **Python console and scripting in the GUI (WP-14.19).** A Console dock (tabbed
  beside Log) holds a Python prompt on an interpreter embedded in
  `alphashape-gui`: it starts on first use, shares its `__main__` namespace with
  scripts, continues unfinished blocks, prints tracebacks without ending the
  session, recalls history with Up/Down and shows engine log lines as they are
  written. `alphashape.application()` returns the new `Application` object
  (`version`, `gui_running`, `document`, `chunk`, `busy`, `enqueue_task(name,
  **params)`, `wait_idle()`); the GUI-only members raise `alphashape.Error` when
  no GUI is running. `alphashape-gui -r script.py` runs a script without a
  window (exit status 0, or 1 when it raised) and `--gui -r script.py` runs it in
  the console of the open window. A build without Python (or without an
  embeddable interpreter, or on Windows for now) shows the Python tab disabled
  with the reason.

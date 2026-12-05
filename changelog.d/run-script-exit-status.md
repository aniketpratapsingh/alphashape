Fixed

- **`alphashape-gui -r`: exit status.** `sys.exit(n)` in a script run with `-r` now sets the process exit status (None is 0, an int is that value, 255 when outside 0..255, any other object is printed to stderr and exits 1) instead of being ignored with "SystemExit ignored". `--gui` and the interactive console keep ignoring it.

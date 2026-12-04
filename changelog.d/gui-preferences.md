Added

- **Preferences, shortcuts, help, crash dialog and translations in the GUI (WP-14.20).**
  Edit > Preferences now has six tabs (General, GPU, Network, Appearance, Navigation,
  Advanced): language, theme, recent-projects count and undo depth; a per-device GPU
  switch that sets the device mask the GPU layer honours (`gpu::set_device_mask`); font
  scale and icon size; mouse bindings and wheel step; log level, undo scratch directory,
  Vulkan validation and an extra Python path. A damaged settings file starts with
  defaults. Edit > Keyboard Shortcuts lists every command with its default, lets you
  rebind or unbind it and shows conflicts without resolving them. Tools > Run Script
  hands a `.py` file to the console, Help > Contents (F1) opens the bundled docs, and an
  exception that escapes the event loop writes `~/.alphashape/logs/crash-<time>.log` and
  offers Open Log, Restart or Quit (nothing is sent anywhere). Translations load from
  `alphashape_<locale>.qm` catalogues; the built-in pseudo-locale `qps-ploc` needs none.
  `UndoStack::set_max_depth` makes the undo depth configurable.

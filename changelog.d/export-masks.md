Added

- **ExportMasks.** New task, `chunk.exportMasks()` and a Photos pane
  "Export masks..." entry that write each camera's mask as a lossless 8-bit
  image (png, tif or bmp; 255 used, 0 masked, the invert flag applied). File
  names follow GenerateMasks' file mode, so an export followed by an import is
  an exact round trip.

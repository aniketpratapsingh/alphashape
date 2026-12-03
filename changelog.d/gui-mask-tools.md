Added

- **Mask tools in the Photo view.** A tools panel offers a rectangle, intelligent scissors
  (a live wire over the image gradient, double-click closes), a paint brush (size 2-200 px,
  hardness) and a magic wand (tolerance, contiguous or not). Shift adds to the masked region,
  Alt subtracts, Esc drops the pending shape and `[` / `]` resize the brush. A gesture edits a
  full-resolution working copy of the mask and commits one undoable command, so a stroke is one
  undo step; the masked region is shown as a hatched overlay.
- **Photo display brightness and contrast.** Two sliders in the Photo view change how a photo is
  shown (never the file or the pipeline input) and are kept in the camera's metadata.
- **Masks mode in the Photos pane.** A toggle draws every photo's mask and coverage badge, the list
  can be sorted by mask coverage or quality, "Low quality only" keeps the photos ranked below the
  25th percentile (which also carry a "low quality" badge), and the context menu gained Generate
  masks, Import masks, Invert masks and Reset masks.
- **Generate Masks dialog** explains the chosen mode and previews the result on the first three
  photos (two-second budget). Convert Images, Locate Reflectance Panels and Calibrate Reflectance
  are in the Tools menu.
- **Models page in Preferences**: status, size and licence of every machine-learning model with
  Download (after accepting its licence), Remove and Verify, and a progress bar.

Added

- **GUI: point-cloud and model tools.** New Point Cloud and Model menus built from the
  task registry (a task that is not registered is not shown, so later ones appear on their
  own), with dialogs generated from each task's schema and a live "N points · x% selected"
  line. The viewport gains point-cloud display modes (Solid, Colors, Classes, Confidence,
  Elevation, Normal, Selection highlight; Colors, the default, is unchanged), rectangle and
  lasso selection, and a classification brush whose stroke is one undo entry. Crop, Remove,
  Invert, Assign Class and Transform Vertices run as undoable commands.

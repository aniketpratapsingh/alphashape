Added

- **Point classification groundwork.** Multi-scale geometric features for
  point clouds (normal, linearity, planarity and sphericity at six scales, 24
  values per point), a gradient-boosted tree classifier over the 18 point
  classes, `classify_cloud` with a confidence gate that leaves uncertain points
  unclassified, and the shared `assign_class` helper. The classifier reads and
  writes LightGBM's text model format with the engine's own parser and
  evaluator, so no LightGBM library is needed to run it; models trained with
  LightGBM load too. An offline `train_classifier` tool trains a model from
  classified LAS files and reports holdout accuracy and mean IoU. Also adds the
  engine's shared k-d tree (`base/algorithm/kdtree.hpp`) and the `PointClass`
  enum.

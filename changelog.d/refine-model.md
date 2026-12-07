Added

- **RefineModel task.** `chunk.refineModel(quality="medium", **{"lambda": 0.5}, neighbourhood=8, min_visibility=2)` moves each model vertex along its normal to where the photographs that see it agree best (multi-view ZNCC over a 7x7 tangent patch, coarse-to-fine line search, neighbour-blended shifts); `quality` "low"|"medium"|"high" runs 2/4/8 iterations. Connectivity is unchanged and the edit is one undoable command. It is a new explicit task, so no existing default output changes.

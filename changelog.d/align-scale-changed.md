Changed

- **Alignment logs a summary of why cameras were or were not registered.**
  MatchPhotos reports keypoints per image, the candidate pairs before and after
  the prematch, why pairs were rejected and the connected components of the
  verified view graph; AlignCameras reports the initial pair search and why the
  cameras left over could not be registered. The scale-validation workflow can
  run the alignment stage alone and accepts extra AlignCameras settings.
- **AlignCameras resects a camera from 6 triangulated points and validates the
  fit.** P3P is determined by 3 points; 6 gives the RANSAC room to reject an
  outlier while letting a camera resect in sparse-overlap areas where
  neighbouring views share only a handful of triangulated tracks. A camera is
  registered only when at least the configured minimum (6) observations are
  inliers, the inliers have positive depth and their reprojection RMS stays
  within the resection pixel bound; when the keypoints were spread over the
  frame by the grid cap below, at least half of its triangulated observations
  must also be inliers. On the 524-photograph block this takes registration
  from 492 to over 500 cameras.
- **`bridge_registration` for AlignCameras (opt-in, off by default).** When no
  camera can be resected (each camera is verified against its neighbours but no
  point is seen by three views, as on a block with little overlap) the solver
  used to stop after the initial pair. With the option on, a camera verified
  against at least two registered cameras is placed from those pair geometries,
  then refined by bundle adjustment; the pair orientations must agree across all
  registered pairs and the candidate pose must reproduce the pair matches before
  it is accepted. Estimated lenses use the fundamental-matrix check for pairs.
  The log reports how many cameras were placed this way. Pass
  `bridge_registration=on` to enable it.

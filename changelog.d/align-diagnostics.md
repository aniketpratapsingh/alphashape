Changed

- **Alignment logs a summary of why cameras were or were not registered.**
  MatchPhotos reports keypoints per image, the candidate pairs before and after the
  prematch, why pairs were rejected and the connected components of the verified view
  graph; AlignCameras reports the initial pair search and why the cameras left over
  could not be registered. The scale-validation workflow can run the alignment
  stage alone.

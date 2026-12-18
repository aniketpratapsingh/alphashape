Fixed

- **DetectFeatures: keypoint caps are spread over the frame.** When the keypoint
  limit (including `keypoint_limit_per_mpx`) cuts the detections, the strongest
  are no longer taken globally from the few high-contrast structures: the
  budget is dealt round-robin over a grid of square cells, strongest first
  within each cell, then re-sorted strongest-first. On an 18 MP block at 250
  keypoints per megapixel this raised the verified pairs from 229 to 370 and the
  largest connected view-graph component from 70 to 98 of 100 photographs.

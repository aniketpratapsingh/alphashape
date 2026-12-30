Added

- **AlignCameras: re-resect or disable cameras with an outlier pose (opt-in).**
  Two new parameters, `fix_pose_outliers` and `disable_pose_outliers`, both off
  by default so default outputs are unchanged. In a small, weakly connected
  block a camera can register with a grossly wrong pose (a reference residual
  of tens of metres) and its depth map then pollutes the dense cloud. A camera
  is a pose outlier when its median reprojection error exceeds
  `max(8 px, median + 5 * 1.4826 * MAD)` of the per-camera errors (no
  reprojection action is taken when more than a quarter of the block exceeds
  it), or when the georeference screen flagged its reference and its pose is
  not supported by the images either (it reprojects over the bound, has too few
  tie points to verify, or re-resection finds a clearly better pose). A flagged
  camera whose pose reprojects well is a bad tag, not a bad pose: it is left
  as it is and logged at info level. `fix_pose_outliers` re-resects an outlier
  from its tie points triangulated from the other cameras (robust PnP, then a
  local refinement) and keeps the new pose only if the error at least halves
  and the inlier count clearly grows; `disable_pose_outliers` disables an
  outlier that was not repaired, so depth maps, the dense cloud, the mesh and
  the ortho leave it out. Tracks the camera sees are triangulated again from
  the remaining cameras. Every action is logged at warning level and recorded
  in the chunk meta as `align/pose_outlier/<label>`. Available in the CLI
  (`--set`), Python (`run_task` keywords) and the Align Cameras dialog.

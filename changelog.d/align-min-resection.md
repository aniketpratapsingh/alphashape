Changed

- **AlignCameras resects a camera from 6 triangulated points instead of 12.**
  P3P is determined by 3 points; 6 gives the RANSAC room to reject an outlier
  while letting a camera resect in sparse-overlap areas where neighbouring views
  share only a handful of triangulated tracks. On the 524-photograph block this
  takes registration from 492 to 505 cameras.

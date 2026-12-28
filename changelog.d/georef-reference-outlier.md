Fixed

- **Georeferencing no longer lets one gross camera reference dominate the fit.**
  The camera-reference screen was bounded only by the declared accuracy
  (5 x the median horizontal accuracy, 70 m at the default 10 m), so a camera
  tens of metres from its tag passed as an inlier and could drive the fit. After
  the declared-accuracy fit, the worst residual is now removed while it exceeds
  the median plus 5 x 1.4826 x MAD of the retained residuals (at least 0.5 m),
  and the fit is redone without it; at most a quarter of the block is removed
  and the screen needs 8 retained references. Only the reference is left out of
  the similarity fit: the camera stays registered, and AlignCameras logs a
  warning with the camera label and its residual. Blocks without an outlier give
  the same result as before.

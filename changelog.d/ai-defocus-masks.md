Added

- **AI and defocus mask modes.** `GenerateMasks` now accepts `masking_mode=ai`
  (U2-Net saliency thresholded at `ai_threshold`, edges snapped to the photo with a
  guided filter of radius 2) and `masking_mode=defocus` (difference-of-Gaussians
  energy over local contrast, guided-filter smoothed, thresholded against the median
  with `blur_threshold`, small regions removed). AI mode needs ONNX Runtime and the
  downloaded, licence-accepted model, and otherwise fails up front with a message
  that names what is missing. The new `guided_filter` and `refine_edges` helpers are
  our own O(N) implementation after He, Sun and Tang (ECCV 2010).

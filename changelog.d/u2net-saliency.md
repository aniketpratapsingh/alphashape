Added

- **U2-Net saliency (`ml::saliency`).** Preprocessing (bilinear resize with
  half-pixel centres, ImageNet mean/std, NCHW), inference through the ONNX
  session, and post-processing (a sigmoid applied once when the model emits
  logits, bilinear resize back to the photo size) for the AI background mask.
  The pure steps are exposed and unit-tested; the held-out IoU test skips until
  ONNX Runtime, the model and the held-out set are present.

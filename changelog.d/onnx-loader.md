Added

- **ONNX Runtime loader and session wrapper.** The groundwork for the optional
  AI features. The engine opens ONNX Runtime at run time (it is never linked
  and no release package carries it), picks API version 16 to 18, and exposes
  `OnnxLoader` (availability and the reason it is missing) and `OnnxSession`
  (a model loaded from memory, its input and output shapes, and `run`). A
  missing or unusable library is reported as `onnx: ...` rather than a crash.
  Point `ALPHASHAPE_ORT_LIB` at the shared library to enable it; see
  `tools/build_onnxruntime.sh` for building one. New CMake option
  `ALPHASHAPE_BUILD_ML` (on by default). ONNX Runtime is MIT licensed
  (Microsoft); the interface declarations in `ort_api.hpp` carry its notice.

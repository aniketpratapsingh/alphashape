Changed

- **Large projects save and load with bounded memory.** A dense product
  (depth-map set, point cloud or mesh) whose encoded size reaches 256 MiB is
  now written to a scratch file and streamed into the project archive, and
  extracted the same way on load, instead of being built as a second full-size
  in-memory copy. Smaller products keep the in-memory path, so an ordinary
  project's bytes and peak memory are unchanged. The threshold is adjustable
  through `ProjectIO::set_stream_threshold`.

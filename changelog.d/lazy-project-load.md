Changed

- **Opening and closing a large project is cheap.** `ProjectIO::load` now reads
  doc.xml and the small containers and leaves the heavy payloads (tie points,
  depth-map sets, dense clouds, meshes with their texture pages, DEMs,
  orthomosaics and tiled models) in the project archive; each is decoded the
  first time something reads it, through the same accessors as before, so every
  command sees identical data. A save writes a payload that was never read by
  copying its stored (still compressed) bytes into the new archive instead of
  decoding and re-encoding it, and the document keeps loading from the archive
  after an in-place save. `alphashape-cli --project ... --task ...` no longer
  rewrites the project after a task that does not modify it (the exports);
  tasks report this through a new `read_only()` flag and `Document::revision()`
  tells a front end whether anything changed. The corruption checks that ran
  while opening (count mismatches, out-of-range indices in a payload) now run
  when the payload is first read. `ALPHASHAPE_EAGER_LOAD=1` or
  `ProjectIO::set_lazy_load(false)` decodes everything while loading, as before.

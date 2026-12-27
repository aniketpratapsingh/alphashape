Changed

- **CI: Coverity capture uploads use the large-file flow.** The weekly scan
  compresses the capture with xz and uploads it through the init, signed-URL
  upload and enqueue steps, avoiding the request-size limit of the old
  single-request endpoint.

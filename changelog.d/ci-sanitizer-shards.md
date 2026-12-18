Changed

- **CI: sanitizer test shards are balanced by duration.** The light tests of the
  sanitizer workflow are packed into eight shards from recorded test times
  instead of a fixed stride, so no shard runs far longer than the others.

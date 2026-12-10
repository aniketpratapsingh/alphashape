Added

- **Basemap under the 2-D views (opt-in).** View > Basemap draws a map beneath the georeferenced
  orthomosaic, reprojected from Web Mercator into the chunk's CRS. The layer is off by default
  and makes no network request until it is turned on; the setting is remembered. Providers are
  data (`basemap_providers.json`, OpenStreetMap the only bundled entry, with its attribution and
  a polite User-Agent), at most two requests run at once, responses are cached on disk under the
  application cache directory with a size cap and the HTTP cache headers are honoured. A provider
  that does not answer shows an "unavailable" chip; the GUI thread is never blocked on the
  network.
- **Matching graph: force-directed layout.** The matching-graph dialog now draws the cameras as a
  deterministic force-directed layout (fixed seed, 200 iterations, edge weight = match count) with
  click-through selection, alongside the existing edge table and component list.

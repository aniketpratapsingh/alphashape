Added

- **HTTPS downloads and the u2net model.** The downloader fetches `https://` URLs through
  libcurl (`ALPHASHAPE_WITH_CURL`, on by default), so AI masking downloads its model from the
  project release on first use. The bundled index now pins the u2net SHA-256.

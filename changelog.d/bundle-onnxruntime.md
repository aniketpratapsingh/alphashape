## Added

- Every package (macOS DMG, Linux .deb, AppImage and tarball, Windows installer) now ships ONNX Runtime 1.18.1 (CPU), so AI masking works in an installed build without setting `ALPHASHAPE_ORT_LIB`. The new `alphashape-cli --ml-status` command reports which library was loaded.

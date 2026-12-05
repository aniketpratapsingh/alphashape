Changed

- **Depth filter: mode table.** `FilterMode` rows (support votes, occlusion test, speckle size, bilateral radius) are now a `constexpr` table with per-call overrides in `FilterOptions`; `aggressive` gains a strict occlusion test and a bilateral smoothing step, and `moderate` (the default) is unchanged. The GPU PatchMatch census decline now reports the device storage-buffer budget and is counted once per process.

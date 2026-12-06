Added

- **Descriptor search indices (opt-in).** Binary-descriptor matching can now use a randomised k-d tree family (`rkdtree`, `kdtree`) or a hashed multi-table index (`hctree`) instead of a linear scan. `MatchOptions` gains `engine` (`bruteforce`, `auto`, `kdtree`, `rkdtree`, `hctree`), `checks` and `seed`. The default stays the exact brute-force scan; `auto` (exact up to 2048 keypoints, an index above) must be chosen explicitly. A `match_descriptors` overload takes prebuilt indices so one index per camera can be reused across pairs.

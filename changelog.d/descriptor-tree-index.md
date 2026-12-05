Added

- **Descriptor search indices.** Binary-descriptor matching can now use a randomised k-d tree family (`rkdtree`, `kdtree`) or a hashed multi-table index (`hctree`) instead of a linear scan. `MatchOptions` gains `engine` (`auto`, `bruteforce`, `kdtree`, `rkdtree`, `hctree`), `checks` and `seed`; `auto` keeps the exact scan up to 2048 keypoints and switches to an index above that. A `match_descriptors` overload takes prebuilt indices so one index per camera can be reused across pairs.

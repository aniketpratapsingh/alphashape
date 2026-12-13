Added

- **BuildModel: out-of-core TV-L1 meshing.** New `out_of_core` parameter (`auto`,
  `off` or `on`, default `auto`) for the depth-map source. With it on, the fusion
  volume lives in bricks on disk: the depth histograms are accumulated through
  the depth-map reader (so a store-backed set no longer has to fit in memory),
  the primal-dual sweeps stream over the bricks, and the surface is extracted
  brick by brick with the same marching-tetrahedra routine, merged on exact
  lattice edges, and decimated (as one mesh when it fits the memory budget,
  otherwise brick by brick with the seam vertices pinned). `auto` switches on
  only when the in-memory volume would exceed a quarter of the memory budget, so
  a model that fits keeps its byte-identical in-memory result. `ooc_functional`
  other than `tv`, `volumetric_masks` and `ooc_tgv_mesh` need the whole volume:
  `on` refuses them and `auto` stays in memory.

Added

- **BuildModel: block models and model groups.** `split_in_blocks` (with
  `blocks_width`, `blocks_height`, `block_size`, `block_overlap`) cuts the surface
  into a grid of per-block model assets, collected in a new model group, with grid
  index, extent and CRS in each block's metadata and a manifest in the chunk
  metadata; neighbouring blocks share their boundary vertices exactly.
  `trimming_softness` relaxes an open trim edge and `clip_to_boundary` is accepted.
  All are opt-in (`trimming_softness` defaults to 0, which leaves the output
  bit-identical). Model groups persist in the project and are undoable;
  Python gains `Chunk.addModelGroup`, `removeModelGroup`, `model_groups`,
  `mergeModels` and a settable `Asset.group` for models.

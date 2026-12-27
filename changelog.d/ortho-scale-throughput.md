Changed

- **BuildOrthomosaic: less time and memory on a block of several hundred photographs.**
  The rectifier now projects a cell into the photograph before it marches the
  occlusion ray, so a tile cell outside the frame (the tile is the bounding box of
  the camera's footprint) no longer pays for a march that was discarded; the
  coloured cells and their bytes are unchanged. The tile cache of the disk spill
  is sized to the crops one window reads instead of half the memory limit, and the
  full-frame reads of the colour pass no longer pass through it. The per-block log
  line reports the cells each test dropped, the phase times, the tile reads and the
  peak resident set.
- **Scale-validation workflow: the orthomosaic stage can start from an earlier run.**
  Dispatch `scale.yml` with `stages=ortho` and `from_run=<run id>` to run that stage
  alone on the DEM-stage project the earlier run uploaded; the stage is judged
  against its own budget in the run summary.

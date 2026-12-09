Added

- **BuildOrthomosaic: `gpu_blend` (opt-in).** Runs the mosaic blend's per-tile pyramid construction and weighted accumulation on the GPU; colour extension, coverage normalisation and the final collapse stay on the CPU. Off by default, so default output and file bytes are unchanged; with it on, the result agrees with the CPU path to within a few grey levels and any device failure falls back to the CPU. Average and disabled blending always stay on the CPU.

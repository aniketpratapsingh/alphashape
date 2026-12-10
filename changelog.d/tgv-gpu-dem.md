Added

- **BuildDem: `tgv_gpu` (GPU TGV smoothing).** New opt-in boolean, default off. When on, the TGV^2 smoothing pass runs as Vulkan compute kernels (the same Chambolle-Pock iteration and stopping rule as the CPU, in float32), falling back to the CPU on any device failure, an oversize grid (above 4096 x 4096) or a device without enough memory. The default CPU path, its outputs and saved projects that do not use the parameter are unchanged.

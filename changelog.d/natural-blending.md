Added

- **Texture: natural (multi-band) blending, Min/Max modes, anti-aliasing and sharpening.** `BuildTexture` accepts `blending_mode` "natural" (Burt-Adelson blend of every visible view, weights cos^2 times an image-border taper), "min" and "max" (channel-wise), plus `anti_aliasing` (2x2 supersampling, default off), `sharpening` (unsharp mask 0-1, default 0) and `dilation_px` (default 4). Defaults are unchanged: the existing mosaic, average and disabled outputs are byte-identical, and the GPU bake declines when a new option is active.

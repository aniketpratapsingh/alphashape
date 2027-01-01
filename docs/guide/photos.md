---
description: "Import JPEG, PNG and TIFF photographs, with focal length and GPS position read from EXIF, in the app or on the command line."
---

# Importing photos

## In the app

Use **Workflow → Add Photos...** or the start screen's **Add photos...**, or drag photographs (or
a folder of them) onto the window. JPEG, PNG and TIFF files are read. Each photograph becomes a
camera in the active chunk.

Cameras take their focal length from EXIF and, when `load_reference` is on, their GPS position
from EXIF (falling back to the XMP position when EXIF has none). XMP orientation, accuracy and
calibration can be loaded too; see the parameters below.

The **Photos** pane lists the cameras. Its context menu holds the per-photo actions, including
mask export.

## Parameters of `AddPhotos`

| Parameter | Default | Meaning |
|---|---|---|
| `filenames` | required | image paths; a directory entry imports the images under it |
| `recursive` | off | include subdirectories of a directory entry, in sorted order |
| `group_by_folder` | off | one camera group per source directory, named after it |
| `strip_extensions` | on | label cameras with the file name without its extension |
| `load_reference` | on | read the EXIF (or XMP) GPS position into the camera reference |
| `load_xmp_accuracy` | off | use the per-photo XMP RTK standard deviations as the reference accuracy |
| `load_xmp_orientation` | off | store the XMP gimbal (or flight) yaw, pitch and roll as the reference orientation |
| `load_xmp_calibration` | on | read calibration from XMP |
| `substitute` | empty | ordered `old=new` pairs applied to every imported camera label |

Run `alphashape-cli --list-params AddPhotos` for the exact list in your build.

## Command line

```sh
alphashape-cli --new site.psx --add-images photos/*.jpg
```

`--new` creates the project with one chunk and runs `AddPhotos` on the images that follow
`--add-images`. Relative paths are resolved against the directory you ran the command from.

## Checking and masking

- `AnalyzeImages` (Workflow menu) measures each photograph's sharpness and ranks it among the
  analysed set, so the weakest can be found and disabled before alignment.
- `GenerateMasks` (Workflow menu) creates masks that exclude regions of photographs from
  matching and the dense stages. `MatchPhotos`, `BuildDepthMaps` and `DetectFeatures` honour
  masks through their `apply_masks` parameter (on by default).
- `ExportMasks` writes masks back out.

## Tips

- Every part of the subject should appear in several photographs; 60-80 % overlap between
  neighbours is a good starting point.
- Keep one site per chunk. Use separate chunks for separate flights or for sets you want to align
  independently and merge later.

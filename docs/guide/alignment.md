---
description: "Match photographs and align cameras to get camera positions, orientations and a sparse point cloud, then refine them with bundle adjustment."
---

# Alignment

Alignment finds where every photograph was taken and from which direction. It has three tasks.

## 1. `MatchPhotos`

Detects keypoints, pairs photographs that probably overlap, and matches them. The result is the
set of tracks (points seen in several photographs) that alignment needs.

| Parameter | Default | Meaning |
|---|---|---|
| `keypoint_limit` | 40000 | keypoints kept per photograph |
| `keypoint_limit_per_mpx` | 1000 | keypoints per megapixel |
| `tiepoint_limit` | 4000 | tie points kept per camera, longest tracks first; 0 is unlimited |
| `generic_preselection` | on | pre-match pairs and keep each image's strongest partners |
| `reference_preselection` | on | choose pairs from camera references (GPS) or capture order |
| `reset_matches` | off | discard existing matches and recompute everything |
| `guided_matching` | off | use the tie points of an existing alignment to find further matches |

`DetectFeatures` runs the keypoint stage alone.

## 2. `AlignCameras`

Incremental structure from motion: it picks an initial image pair, adds cameras one at a time and
refines with bundle adjustment. The result is the camera poses and a sparse point cloud. It needs
the matches from `MatchPhotos`.

| Parameter | Default | Meaning |
|---|---|---|
| `cameras` | empty | align only the listed cameras (by label or id) against the existing tie points; every other aligned camera keeps its pose |
| `by_reference` | off | start from the cameras' reference positions instead of choosing an initial pair; needs references on at least 80 % of the cameras, and falls back to ordinary alignment with a warning if the referenced start does not reproject |
| `reset_alignment` | off | discard the alignment and realign everything; derived products are marked stale, not deleted |
| `fit_intrinsics` | off | refine focal length, principal point and distortion during alignment |
| `fix_pose_outliers` | off | re-resect a camera whose pose is a gross outlier |
| `disable_pose_outliers` | off | disable such a camera instead |

The **Tools** menu also offers **Show Matching Graph...**, **Camera Components...**,
**Reset Alignment**, **Align Selected Cameras** and **Align by Reference**.

## 3. `OptimizeCameras`

Refines the calibration and poses with a bundle adjustment. It is optional and can be re-run, for
example after adding ground control. Each calibration term can be switched on or off:

| Parameter | Default |
|---|---|
| `fit_f`, `fit_cx`, `fit_cy` | on |
| `fit_k1`, `fit_k2`, `fit_k3` | on |
| `fit_p1`, `fit_p2` | on |
| `fit_b1`, `fit_b2`, `fit_k4` | off |
| `fit_rolling_shutter` | off |
| `adaptive_fitting` | off |

## Command line

```sh
alphashape-cli --project site.psx --task MatchPhotos --set keypoint_limit_per_mpx=10000
alphashape-cli --project site.psx --task AlignCameras
alphashape-cli --project site.psx --task OptimizeCameras
```

## Checking the result

In Python, `chunk.aligned_camera_count` against `chunk.camera_count` tells you how much of the
set aligned.
If few cameras align, add photographs that bridge the gaps, or match again with more keypoints.
Limits of this stage are listed under [known limitations](../limitations/known-limitations.md).

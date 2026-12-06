### Added

- **OptimizeCameras rigs (opt-in).** With `fit_rig=true` the cameras of each fixed camera group keep their relative pose during bundle adjustment: the group's first camera stays free and every other camera is tied to it by a six-residual relative-pose constraint (rotation sigma 1e-4 rad, translation sigma 1e-4 times the camera distance). Optional `camera_groups` limits it to named groups, and `CameraGroup::rig` stores reference offsets in the project file. Off by default, so default output is unchanged.

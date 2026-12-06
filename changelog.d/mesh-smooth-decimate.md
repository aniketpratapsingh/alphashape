Added

- **SmoothModel and DecimateModel tasks.** `chunk.smoothModel(strength=0.5, passes=1, anisotropic=True)` runs implicit cotangent-weighted smoothing (volume-preserving on closed meshes, creases kept when anisotropic); `chunk.decimateModel(face_count="low"|"medium"|"high"|"custom", face_count_custom=200000, preserve_boundary=True)` runs quadric decimation to 1/8, 1/3 or all of the current faces. Both are new explicit tasks and each edit is a single undoable command; no existing default output changes.

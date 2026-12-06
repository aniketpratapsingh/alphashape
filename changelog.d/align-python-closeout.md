Added

- **Python alignment surface close-out.** `Sensor.rolling_shutter` reads a sensor's rolling-shutter description, and `Chunk.set_sensor_rolling_shutter` and `Chunk.set_sensor_type` (frame, fisheye or spherical) set them. A new `python_alignment` test drives match, align, depth and cloud on the three-view scene, checks that the numbers survive a save and load within 1e-6, and checks that every new alignment keyword is declared and accepted. `LIMITATIONS.md` records the rolling-shutter, spherical, component and hierarchical-alignment limits. Nothing changes for existing scripts.

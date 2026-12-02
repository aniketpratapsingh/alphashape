Added

- **Reflectance panels and calibration (`LocateReflectancePanels`,
  `CalibrateReflectance`).** Finds the reference sheet's AprilTag in each photo
  and measures the grey panel printed below it (median DN per channel, 30 px
  inside the border), then derives a per-camera, per-channel gain from the
  panel's CSV calibration (`reflectance = (DN - black) * R_panel / (DN_panel -
  black)`). Gains live in camera meta (`calibrate/reflectance_gain`), so the
  project format is unchanged, and `ConvertImages` with `calibrate_colors`
  applies them. Panel CSV load and save are included; `sun_sensor` is refused
  with a clear message (it needs M23).

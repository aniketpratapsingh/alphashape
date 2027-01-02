Added

- **Try the sample project.** Help > Try the Sample Project... (and a button on the
  start screen) downloads 18 real drone photographs, checks them against the
  `SHA256SUMS` of the release they came from (the running version's own release
  first, so release candidates work, then the newest), unpacks them and starts a project with them, with a
  progress bar and a Cancel button. `alphashape-cli --fetch-sample <dir>` does
  the same on the command line and prints the commands to run next. Nothing is
  downloaded unless you choose it. Every release now carries the photographs as
  `alphashape-sample-brighton-beach.zip` (OpenDroneMap, BSD 2-Clause, licence
  included), also without a version in the name so `releases/latest/download/`
  always serves it.

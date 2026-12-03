Added

- **Model manager and `DownloadModels` task.** Machine-learning models are
  fetched on first use instead of shipped. A bundled index
  (`ml/model_index.json`) pins each model's size, SHA-256, download URL and
  licence. The manager keeps verified files in the per-user model directory
  (`ALPHASHAPE_MODEL_DIR` or the `model_dir` argument override it), resumes an
  interrupted download with an HTTP `Range` request, checks size and SHA-256 on
  every load, and deletes a file that fails with `File integrity is broken`
  plus both digests. A model can be used only after its licence has been
  accepted (recorded per model and digest; a changed digest asks again).
  `DownloadModels` (`models`, `accept_licence`, `model_dir`, `url_base`) runs
  this with progress. The engine has no TLS client yet, so `https://` downloads
  report that clearly and name the file to place by hand; `http://`, `file://`
  mirrors and `url_base` work. The `u2net` entry carries a placeholder digest
  until its mirror release is published, so it is refused until then.

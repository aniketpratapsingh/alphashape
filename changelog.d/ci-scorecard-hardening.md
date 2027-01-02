Security

- **CI hardening.** Every GitHub Action is pinned to a full commit SHA, ad-hoc
  `pip install` steps use exact versions, `publish.yml` starts from read-only
  token permissions, and the build's cache is only written by runs of the
  triggering commit. Releases now also carry `provenance.sigstore.json`, the
  Sigstore bundle of the installers' build-provenance attestation, so the
  provenance can be verified offline with `gh attestation verify --bundle`.

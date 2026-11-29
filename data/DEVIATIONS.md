# Deviations from the registration in the data step

Each entry says what the registration required, what happened, and how we contained it. The paper's
deviations list repeats every entry.

## 1. S3: the Bank's curve archive was fetched before the maturity convention was recorded

- **Required.** The S3 row: "Before any fetch, the data step records the maturity convention the Bank's
  curve documentation states."
- **What happened.** The third fetch's manifest included the Bank's daily implied inflation archive
  (`glcinflationddata.zip`, 24,886,066 bytes, SHA-256
  `10261c58c3d459af9bc64e3a2c0ad8395fb5f52826e73f8b5787f3ca6ceb9519`, fetched 2026-11-29T19:18:21Z). It
  downloaded while the convention's blind double extraction was still running. We made this error when we
  built the manifest.
- **Containment.** The fetch script hashes what it downloads and never opens or unpacks it. Nobody opened
  the archive, and it was made read-only. The convention readers worked only from the Bank's curve
  documentation. The archive stays unopened until the convention is committed here, in a dated commit that
  precedes any read of it.

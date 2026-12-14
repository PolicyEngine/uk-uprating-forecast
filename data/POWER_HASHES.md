# Power simulation: hashes committed before any score

The registration commits the power simulation's outputs before any score on this paper's series.
The files themselves are released with the results; each is identified here by its SHA-256.
Every file came from code at commit 4a68aaf.

| File | What it is | SHA-256 |
|---|---|---|
| `forward-A0M.npy` | The A0M forward fit's draws on 1994–2026, seed [20261201, 2026, 1, 0]; they generate the synthetic data. It passed the convergence gate. | `e654b7d4be69b2f52f5a50390a750153e0ededb9427c527bc52322bd5870d2fe` |
| `power.json` | Every phase's results: the λ searches, scenarios 0–8, the iid-e sensitivity, the calibrated c\* and κ for each test, and the plug-in check. | `5d2f6aa21a88bd1910288eb875fef422f0822e156f1a30190ffa7194d829a022` |
| `calibration.json` | The primary calibration: c\*, κ and the nominal shares for each test, from scenario 0. | `bc99538c46d625cef00c1228f0d4768153deb036e1a94d37dffb287353d8855d` |
| `iid/calibration.json` | The same calibration under iid forecaster errors. | `93380053e705ebf25d466a4a4dd6533b601eafe2082962fa2763265e24427596` |
| Checkpoint manifest | The SHA-256 of all 296 files in the power output folder (the files above, the search logs, the run record and every sealed checkpoint), one line per file. | `cb9a90cd3de8efcc8e4996f1505a5be4d00b5157e7e8a4c2ef125878da291586` |

The manifest is the output of this command, run inside the power output folder:

```bash
find . -type f ! -name .lock -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256
```

`power.json` can be rebuilt from the sealed checkpoints. At a checkout whose fitting code matches
4a68aaf (the runner refuses any other), rerunning `scripts/power.py` on a copy of the folder computes
nothing new. Every field it writes matches, except the commit recorded in its provenance and so each
record's own checksum; at 4a68aaf itself the files are identical.

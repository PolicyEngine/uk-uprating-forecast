# Power simulation: hashes committed before any score

The registration commits the power simulation's outputs before any score on this paper's series.
The files themselves are released with the results; each is identified here by its SHA-256.

| File | What it is | Code | SHA-256 |
|---|---|---|---|
| `forward-A0M.npy` | The A0M forward fit's draws on 1994–2026, seed [20261201, 2026, 1, 0]; they generate the synthetic data. It passed the convergence gate. | 4a68aaf | `e654b7d4be69b2f52f5a50390a750153e0ededb9427c527bc52322bd5870d2fe` |

`power.json` (every phase's results, including the calibrated c* and κ) and `calibration.json` are
added here when the run completes, before any score.

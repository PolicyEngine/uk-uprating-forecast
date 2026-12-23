# Forecast draws: hashes committed before any score

The registration stores the draws with their SHA-256 hashes before any score is computed. The draws
themselves are released with the results; each file is identified through the manifest below.
Every file came from one run of `scripts/fit_arms.py` (run `c2bce188b68e49e9997a7e33ee89ecbc`) at
commit af69fc2, finished on 22 December 2026 (UTC). The run stopped and resumed several times;
a resumed run keeps every sealed record after checking it.

| File | What it is | SHA-256 |
|---|---|---|
| `manifest.sha256` | The SHA-256 of all 13,559 other files in the run's output folder (the run record, the index, and every sealed fit, set of uniforms, forecast path, combination and forward distribution), one line per file. | `2bf40c30b73c1738e6578c3d058dab88d473910b4d681697fe88d7b9177fa063` |
| `arms.json` | The run's index: the 6,317 sealed records, the versions of the code and inputs behind them, and the arms that could not be tested. | `3e774f2d24762decfeb7a418ae134ee995545b9bbd768c0e018bc3fec9ccc57a` |

The manifest is the output of this command, run inside the output folder:

```bash
find . -type f ! -name .lock ! -name manifest.sha256 -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256
```

The scorers refuse any set of draws whose manifest is not listed here.

## Doubled draws

The registered Monte Carlo check called for doubled draws. On 23 December 2026 (UTC),
`scripts/fit_arms.py --doubled` added them to the same run at the same commit, before anyone scored them.
We had deleted the base run's uniforms and combinations to save disk space. We rebuilt them first, and
the rebuilt folder gave the manifest above. The doubled run changes none of the base run's files except
the index, which now covers both sets.

| File | What it is | SHA-256 |
|---|---|---|
| `manifest.sha256` | The same command's output after the doubled run: 17,719 files, 4,160 of them new. | `05eb6181632a5d321e7685f97212b2acb205a4084804e56bc3be4058914b4ba4` |
| `arms.json` | The index of all 8,202 sealed records. | `0f77aebfc1bc03753ca59e5998ba0ed438c72063c6f5b2ad5b86374b7dc7370f` |

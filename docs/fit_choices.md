# Arm fits and forecast draws: choices the registration leaves open

*Written 15 December 2026 and revised on 16 and 17 December after independent reviews, all after the pre-fit checks
and the power simulation, and before any backtest fit, forecast draw or score on this paper's series. Two sets of
earlier fits used real data: the A0M forward fit the power simulation needed (`data/POWER_HASHES.md`), and the
sampler check's refits of B1, which reproduce posteriors already published (`data/validation.json`).* Each item
names the registration's words it reads and the reading we take. This file's history holds each revision. A change
made after the first backtest fit goes in `data/DEVIATIONS.md` with its date. `s` numbers are those of
`docs/model_choices.md`. Items 6, 7, 8, 11, 12, 14, 17, 18, 20 and 22 include choices of ours beyond the
registration's words.

1. **Which arms take seed sets 1–4.** "Sets k = 1–4 vary both the sampler seeds and the path seeds", and the
   Monte Carlo check runs on the primary statistic and on every log-score contrast: A0, A0M, A1′ and S5's
   bridge model, with every combination built on them. A1 is a reproduction check and runs at k = 0.
2. **The A0M forward fit is the power simulation's.** It has the same seed, [20261201, 2026, 1, 0], data and
   sampler, so we reuse its draws, checked against the SHA-256 in `data/POWER_HASHES.md`. No data file it read
   has changed since: five sit in the triple lock checkout at the same pinned commit, and the sixth,
   `data/dates/vintage_needed.csv`, is byte for byte the copy it read.
3. **Which arms each sensitivity refits.** Start years: A0 and A0M. σ median, m_e's prior, the other vintage
   and ν fixed at 30: A0, A0M, S5 and A1′. atanh ρ centred at 0.4: A0, A0M and S5, since that is already A1′'s
   prior. Information at EFO publication: A0M and S5. The CPI-only reading: A0M.
4. **Starts under a changed prior.** "Starts: four independent prior draws": from the prior being fitted.
5. **μ_B and its variance.** "The mean over its draws": μ_B(o, h) is the mean over the 5,000 stored paths, and
   var_d μ_d the variance over the 2,500 draws of each draw's own predictive mean.
6. **C's draws.** "The mean over the current origin's base-arm draws": the 2,500 draws whose paths are scored.
   The Laplace form in `docs/power_choices.md` (A2) belongs to the power simulation alone. For each earlier
   year, C conditions A0M's scale w(t) on that year's readings as the current origin's data set holds them: in
   the months the current origin's z(o) rule sets, for every year, not the months each earlier origin's own fit
   used. At 2021 those are December CPI and September–November pay in the main configuration, and January CPI
   and October–December pay under s = 16.
7. **An origin whose fit fails the gate twice**, or keeps no draw below the spectral-radius cut, gives no
   forecast, so its cells leave β's likelihood at later origins in that configuration as well as every
   contrast. A forward fit that misses the gate leaves no forward distribution and no β mapping for its base,
   and the encompassing estimates for that base are reported as unavailable.
8. **The truncated β (s = 12).** Redraws come from a fifth stream spawned from the forecast-path seed. The
   four registered streams do not change when more are spawned. Where less than 10⁻⁴ of a variable's posterior
   lies in the unit cube, estimated from a sixth stream, rejection could stall, so a Gibbs sampler draws from
   the same truncated Gaussian, and the record says so. We report the accepted draws' mean and SD. The mass
   in the cube comes from 200,000 pilot draws. The Gibbs sampler runs 1,000 sweeps of as many parallel chains
   as there are draws, each started at the posterior mean clipped to the cube, and keeps each chain's last
   vector; the record names the method used for each variable.
9. **Uncovered signal cells.** Where a signal does not cover a variable, δ = 0 there, which leaves A0M's
   marginal exactly. β learns a variable only from that signal's covered earlier cells of it.
10. **β at the forward origin** learns on up to 52 cells, the base arm's cells at the origins whose fits passed,
    with C averaged over every retained forward draw, over calendar years 2010–2026.
11. **Information at EFO publication (s = 16)** changes the readings z(o), the term the z(o) rule defines, and
    leaves the signals as the family commit fixed them. The wider reading would also move S2's edition at the
    2020 and 2021 origins and S3's curve month at the origins whose information date fell before March; we did
    not take it, because the sentence that sets this sensitivity compares the publication date with each
    reading's first release. By each EFO's publication day ONS had published January CPI and October–December
    pay at every origin (`data/dates/efo_publication_dates.csv`), so only the 2020 and 2021 origins change.
    A0M and S5 are refitted at all 13 origins under the seeds reserved for this item, so one configuration
    never mixes seeds. The other 11 origins' base fits differ from the main ones only by Monte Carlo error; β
    at 2022 also learns from 2020's changed one-year forecast.
12. **A0M without the earnings reading (s = 24).** The likelihood drops z_e's row and column in every year. At
    origin o one reading is known, so k = 1 and q = v_c(o)²/Σ_v,cc. With Σ_v = L_v L_v′, the unknown surprise
    is v_e = (L_v,ec/L_v,cc) v_c + L_v,ee √w ζ, ζ ~ N(0, 1), and ζ takes the column of Z that v_e would. ψ_e
    leaves the likelihood, and σ_v,e, ρ_v and g_e enter only together, through pay's variance and its
    covariance with the CPI reading, so the priors separate them. In β's C, the conditional mean of w(t) given
    one reading is (ν + q)/(ν − 1), an origin-year error has covariance ω(Σ + b b′) with b = (0, g_e L_v,ee),
    and later years keep G v + u.
13. **Quarterly f (s = 17): not tested on this record.** See `data/CHECKS.md`.
14. **The forward distributions' sensitivities** are the two the registration names for them: the latest
    vintage, whose jump-off it gives, for A0 and A0M on their own, and the β mapping (s = 25).
15. **β-prior sensitivities** (s = 10–13) apply to S2–S4 as well, which share A2M's prior and learning.
16. **Log-score uniforms.** We store them with the draws. The w paths they give are recomputed from stored
    files, and each must match a SHA-256 recorded before any score.
17. **Doubled fits** keep 200,000 iterations, with the gate's one rerun at four times that. A fit that first
    passed only on its rerun keeps 800,000, once. Either way, a doubled fit that misses the gate has no
    doubled result. The truncated β (s = 12), which the registration reports beside every verdict, doubles with
    set k = 0. No other sensitivity doubles, and the forward distributions and the encompassing estimates stay
    on the original draws.
18. **One frozen commit.** The fits, draws and scores run at one commit that holds all their code, the scoring
    code included. Nobody reads a forecast value, a β or a path before that commit, and no score is computed
    before the draws' hashes are committed. If a file that only computes scores needs a correction after
    that, `data/DEVIATIONS.md` records it and the fits stand: the run's index lists every source file's hash,
    so anyone can check that nothing else changed.
19. **The checkout's path.** "Records the path in `provenance.json`": we check the full path at every start and
    record it relative to the pinned checkout, with that checkout's commit, because these files are public.
20. **Reading the inputs.** The runner loads every input file before the first fit, between two checks of their
    hashes against the run's record, and every later step uses those copies. The files it reads from the triple lock
    checkout are held by that checkout's pinned commit and a check that its tree is clean, not by the run's input
    digest. B1's file inventory comes from a second read of the same files by the frozen loader, so an edit made and
    undone between the two reads would escape both checks; nobody edits the run's checkout while it runs. Before any
    fit the runner also checks each signal's covered cells against `data/signal_family.csv` (for S3's two
    alternative windows, the number of covered cells at each horizon that `data/SIGNAL_FAMILY.md` fixes), and the
    imported A0M forward fit's record and draws against SHA-256 values fixed in the code. It compares the code, the
    inputs and the package versions with the run's record again before each step and before it publishes. A change
    of operating system version does not stop a resumed run. It could alter the last digits of later results, so
    each record names the system it ran under. The imported forward fit's own record predates that field, so its
    original provenance names none; the run's copy names the system that imported it.
21. **Each record's inputs.** A record lists the SHA-256 of the files its own fit read; for the imported forward
    fit, the files the runner read when it imported it, which item 2 checks against the fit's own. Some results
    also rest on files an earlier origin read: β at every origin learns from earlier origins' forecasts, and at
    2022 under s = 16 from 2020's changed one. Those files sit in the earlier records' inventories. The run's input
    digest covers every file in `data/dates` and `data/compiled`; item 20 says how the rest are held.
22. **The output folders.** The runner and the scorer each refuse a new folder that holds anything but their own
    writers' temporaries, delete only those, and stop on any file their index does not list, except the
    `.DS_Store` file Finder writes when someone opens a folder, which they never publish. The runner takes the hash
    of each file it writes from the bytes it wrote. On a resume it takes earlier files' hashes from the bytes it
    reads back once their seals pass, and the scorer hashes its files from disk when it writes its manifest, so a
    file someone re-sealed between runs would enter a new manifest. The arms manifest's digest, committed before
    any score, anchors the draws.

# Scores and inference: choices the registration leaves open

*Written 15 December 2026 and revised on 16 and 17 December after independent reviews, all before any backtest fit,
forecast draw or score on this paper's series. Two sets of earlier fits used real data: the A0M forward fit the
power simulation needed (`data/POWER_HASHES.md`), and the sampler check's refits of B1, which reproduce posteriors
already published (`data/validation.json`).* Each item names the registration's words it reads and the reading we
take. This file's history holds each revision. A change made after the first backtest fit goes in
`data/DEVIATIONS.md` with its date. `s` numbers are those of `docs/model_choices.md`. Items 3, 7, 10, 11, 12, 14,
15, 17, 20 and 21 include choices of ours beyond the registration's words.

1. **Energy score pairs.** N = 2n paths in n antithetic pairs. The second term averages ‖X_i − X_j‖ over the
   2n(n − 1) pairs i < j that are not mirrors, exactly, for every arm, variable set and treatment.
2. **The suspended treatment's 2021 cells.** "We score its 2021 cells on CPI alone": the energy score takes
   the CPI column with item 1's estimator, the log score the mixture's CPI marginal, and CRPS, RMSE and
   coverage have no 2021 earnings cell. Combinations use the β learned under the same treatment.
3. **The truncated β** (s = 12) has no Gaussian posterior to integrate, so each of its 500,000 components
   takes its draw's accepted β. Its other scores come from its paths like any arm's. Beside every arm's log
   scores we report how many draws each cell's density rests on (1/Σp², p a draw's share), since a cell
   resting on few draws scores too high on average.
4. **The fixed-month random walk** repeats the January CPI rate and the October–December pay rate at every
   origin, the months its name fixes, in the arm's vintage. Three came out after their origin's information
   date, and the table names them: January 2020 CPI, January 2021 CPI and October–December 2020 pay.
5. **Permutation seeds in the triple lock functions** (path energy and the rule statistics) are the origin
   year, as that code's own backtests set them, so every arm shares its permutation.
6. **κ.** The primary contrast's energy score under the measured treatment takes its own κ on each of test B,
   test A and test B without 2021–23, the statistics those were simulated from. Everything else takes test
   B's: the primary's log score, its leave-one-out sets, and every other contrast on every set.
7. **Holm's family** runs on the measured treatment's one-sided p-values from the energy score, each side
   separately. The suspended treatment's signal statistics are descriptive. The family stays five: a signal
   that lost every cell to the convergence gate is unavailable and keeps its place with p = 1. On test A,
   without 2021–23 and in each leave-one-out set, Holm runs again over the five before we say whether a
   signal's verdict holds. Holm adjusts the energy score only: the log score's signal statistics are
   unadjusted and labelled secondary.
8. **Dropping a target year or an origin** removes its cells from the statistic. β is not relearned.
9. **How far 2021–23 drives a result:** Σ Δ_T/n over those years beside Δ̄, and the same share of each arm's
   mean score, for the energy and the log score.
10. **The secondary bootstrap's stream** restarts from its seed for every contrast and block length.
11. **The encompassing regression.** "The same model on all 52 cells": the hierarchical model with its
    registered prior. By horizon is β_k,h's posterior and pooled is b_k's. C averages over the forward fit's
    retained draws, so the by-horizon result is the β the combined forward path uses. Its bootstrap resamples
    target years in circular blocks of three, the last cut to length, 10,000 times, from seed 20261206, and
    refits the same model each time, with C⁻¹ scaled on both sides by the square root of each year's count.
    Every resample has a solution, and counts of one return the estimate itself. The intervals are
    descriptive: in six synthetic settings with a stylised covariance, 90% intervals covered β 74% to 95% of
    the time (`scripts/encompassing_bootstrap.py`).
12. **The Monte Carlo check.** The standard deviation of the statistic over the five seed sets (divisor 4)
    against a tenth of the base set's Daniell standard error, before κ. Every log-score contrast that the five
    sets support is checked: the twelve named ones under both treatments, the suspended primary without target
    year 2021, and A2M − A0M and A2 − A0 with β at its posterior mean. The check compares the sets on the cells
    all five share, which its row lists; each set's own outcome uses that set's own cells. If any registered check fails, every
    arm and seed set doubles once. Statistics whose own check failed are then reported from the doubled draws,
    the others from the original draws, and both are published. The doubled draws' hashes are committed before
    they are scored. The check then repeats once on them, against the doubled base set's own standard error.
    There is no second doubling.
13. **Sensitivities** report the statistic, its interval at test B's κ and the three-way outcome, for every
    contrast whose arms the change touches. Arms it does not refit come from the base set.
14. **Forward summaries.** Lead changes count over 2027–2030 for every path set and over 2027–2038 for the
    base arms. Cumulative growth compounds 2027–2030. Quantiles interpolate linearly between order statistics.
    The latest vintage's A0 and A0M are reported beside the main ones.
15. **The verdict sentences.** Each verdict has one sentence, on one row: the primary's, from the base set or, if
    its check failed, the doubled base set; the six secondary contrasts' under both treatments; and the five
    signals' under the measured treatment. The other seed sets' outcomes are reported, not as verdicts. The primary
    and secondary sentences are the registration's. It fixes none for a signal, so we use the primary's three
    with the signal's name in place of the OBR's projection. S1 and S5 have no learned weight and drop that
    clause, and S1's comparator is the annual-only forecast. A signal's sentence follows Holm's outcome, even where
    its own interval excludes zero, and says so. Every sentence ends with the mean score difference, its 90%
    interval and whether the verdict holds without 2021–23 and on test A, in points, to two decimals, or more until an
    end that is not zero shows its sign. `src/uprating_model/contrasts.py` holds the exact text.
16. **Two implementations.** A second scorer, written from the registration by someone who had not seen the first,
    recomputes the energy and log scores of every base-set arm, every contrast's statistic, interval and p-values,
    Holm's procedure and the encompassing estimates' means and standard deviations from the same stored draws. It
    compares them with the score records, `scores.json` and `contrasts.json`, checks every file the score folder's
    manifest lists, and names that manifest in its own record. Every arm, origin, cell, contrast and subset must
    match in both directions. We report no score until the two agree to 1e-9 and on every outcome, for the base set
    and, if the draws double, for the doubled base set. Everything else the scorer publishes is checked by tests of
    the first scorer, not by a second implementation: CRPS, coverage, RMSE, the path and rule statistics, each arm's
    mean scores and their 2021–23 shares, the concentration measure, the secondary bootstrap's intervals, the
    encompassing quantiles, the truncated β's draws, the Monte Carlo check, the sensitivities' and other seed sets'
    contrasts, the A1 reproduction, `beta.json` and the forward summaries. The second scorer's first commit holds it
    as its author delivered it. Both then ran on invented data, and we changed the second where it finds κ and
    Holm's results; that the suspended primary without target 2021 is compared as a contrast of its own; that a base
    fit which missed the gate twice has no doubled fit; and that the critical value and its one-sided level are not
    compared where a statistic has no interval. After a review we changed what the second compares (`scores.json`,
    the key sets in both directions, a forward fit that missed the gate, an arm whose fits all missed it), which
    package it runs and what it prints. Whoever made most of those changes read a test that runs both scorers,
    though not the first scorer's code; the change for an arm whose fits all missed the gate came from someone who
    had read the first scorer and matches its list of arms. None of them touches how a score or statistic is
    computed. The same review changed the first scorer's Holm scope (item 7), the Monte Carlo check's outcomes, its
    labels (item 20), what `scores.json` lists (item 18) and the forward rows' set names (item 19). No score or
    statistic formula changed in either.
17. **Undefined statistics.** A set needs at least three target years and a standard error above 10⁻¹² of its
    Δ_T's root mean square. Otherwise we report no interval, p-value or outcome, and Holm's procedure takes p
    = 1.
18. **Uncovered signal cells.** Cell statistics use each signal's own cells, and a horizon without any is
    unavailable. The path and rule statistics need whole paths, so for S2–S4 they run on the combined path
    with A0M's draws in the uncovered places. `scores.json` lists a signal's cell scores on its own cells only.
19. **Which draws a number comes from.** Every reported statistic names its draws (original or doubled), seed
    set and cells. The encompassing estimates always come from the original base set. A forward row names two
    sets: `draws_cfg`, the fit whose draws it summarises, and `verdict_cfg`, the set whose contrast gives its
    verdict. Its name gives the β mapping.
20. **Labels.** Every contrast row names its score's role. The energy score is primary and the log score
    secondary, so the primary contrast's log row reads "primary contrast, secondary score".
21. **A run whose inputs changed.** After its jobs and again before it publishes, the scorer checks the inputs,
    the draws' manifest and the calibration against the run's record. If they changed, or it cannot check them,
    it marks its output folder rejected and will not resume it, and the scores are redone in a fresh folder. A
    change undone between the two checks, or followed by a crash, leaves no mark; nobody edits the run's checkout
    while it scores.

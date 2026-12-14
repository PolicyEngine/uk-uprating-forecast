# Power simulation: choices the registration leaves open

*Written 14 December 2026, after the pre-fit checks passed and before the data-generating fit, any
arm fit on this paper's series, any power replication or any score.* Each item names the registration's
words it reads ("Power simulation, committed before any real-data score", unless another section is
named) and the reading we take. Amendments made before the data-generating fit are dated at the end of
this file; a change after it goes in `data/DEVIATIONS.md` with its date.

1. **The data-generating fit.** "We fit A0M on 1994–2026 after the commit": the A0M forward fit of
   Forward distributions, on the as-published vintage and measured series from start year 1993
   (transitions 1994–2026, readings through z(2026)), with the arm fits' sampler, starts, lengths,
   convergence gate and rerun rule (Fitting), seed [20261201, 2026, 1, 0]. Its retained draws, those
   with spectral radius below 0.98, form the pool the replications draw from. If it misses the gate
   after its rerun, the power simulation cannot run as registered, and we report that instead of
   substituting another fit.
2. **Each replication's streams.** `SeedSequence([20261202, scenario, replication])` (or
   [20261203, g, replication] in a λ search) spawns five streams in the registered order: the
   true-parameter draw, the synthetic history, e, the plug-in draws and the plug-in check's MCMC fits and
   paths. The fifth goes unused outside the plug-in check.
3. **"One posterior draw per replication as the true parameters".** One index drawn uniformly from the
   pool by the first stream.
4. **The synthetic history.** Simulated from the true parameters by the second stream, conditional on
   the as-published s(1993) on which the data-generating fit conditions, year by year: one w(t) from
   IG(ν/2, ν/2) shared by u(t) and v(t), then v(t) and u(t), as A0M's likelihood reads them. It gives
   s(1993)–s(2026) and z(1994)–z(2026), with z_e missing before 2002. At origin o the base arm sees
   levels through s(o − 1) and readings through z(o), as the real data sets are cut, and the cells
   score s(o + 1) to s(o + 4). *Amended below (A1).*
5. **"Posterior mode".** The maximum of A0M's registered log posterior (Student-t likelihood and
   registered priors) on the sampler's unconstrained scale, log-Jacobians included: the density the
   sampler targets. L-BFGS-B with central-difference gradients from four starts, prior draws with
   spectral radius below 0.98 drawn once per replication from the fourth stream's first child and shared
   by the 13 origins. We keep the highest optimum, whether or not the optimiser reports convergence and
   whatever its spectral radius, and report how many modes missed convergence or reached 0.98; a
   four-year forecast is defined either way. In a pilot on histories simulated from prior draws (a stream
   outside the registered list), the four starts reached the same optimum in all 520 fits, and 8 modes
   (1.5%) had spectral radius at or above 0.98.
6. **"Gaussian shocks" and "2,000 draws per cell".** Given the mode θ̂, the plug-in predictive of cell
   (o, h) is the Gaussian with the mean and covariance that A0M's registered predictive has under θ̂:
   mean m + Φ^h (Φ x(o − 1) + G v(o)), and covariance Φ^h Σ Φ^h′ times year o's conditional mean of w,
   (ν + q)/ν (Forecast draws, k = 2), plus, for each later year t up to o + h, Φ^(o+h−t) (Σ + G Σ_v G′)
   Φ^(o+h−t)′ times ν/(ν − 2). "Gaussian" names the shape, so the predictive keeps the t's covariance;
   a Gaussian at the scale matrix alone would shrink every spread by ν/(ν − 2). Each cell takes 2,000
   standard-normal pairs from the fourth stream's second child, and the base arm and A2M use the same
   pairs (common random numbers).
7. **μ_B in the plug-in pipeline.** δ, r and the null's f use the plug-in predictive's exact mean, the
   "predictive mean" of A2, A2M and the weight on the OBR, not the mean of its 2,000 draws.
8. **β in the plug-in pipeline.** As registered, in closed form from the earlier cells, with C the
   current origin's C_d at the single draw θ̂(o), q from θ̂(o) and the synthetic readings, and no
   var μ term, since one draw has no spread. Each of A2M's draws adds β ∘ δ, β its posterior mean plus
   its Cholesky factor times that draw's Z_β, from the fourth stream's third child. *Replaced below
   (A2).*
9. **The synthetic forecaster.** μ* and τ are A0M's conditional mean and predictive standard deviation
   given s(o − 1) and z(o) under the true parameters, in closed form as in item 6. Per origin, in calendar
   order, the third stream draws two standard normals for a and then eight for ε (CPI's horizons 1–4,
   then earnings'), each set multiplied by the Cholesky factor of its registered correlation. The iid-e
   sensitivity uses the same eight raw normals, unrotated, so every cell's e is independent with the
   same variance and seeds. The forecaster's s(o + h) is the synthetic outturn the cell scores.
10. **The energy score in the power simulation.** Each cell's second term is the mean over ten
    permutations π_j, j = 0–9, of the mean of ‖X_i − X_π_j(i)‖ over the draws. π_j is
    `np.random.default_rng(np.random.SeedSequence([20261130, j])).permutation(N)`, N being the cell's
    draw count, the same ten for every cell, arm and replication.
11. **The statistics.** Per cell Δ = ES(A2M) − ES(A0M) on the synthetic outturn (the synthetic record
    has no suspension, so only the measured treatment applies). Test B pools the 13 origins (2010–2022),
    52 cells and target years 2011–2026 (n = 16); test A pools origins 2016–2022 and target years
    2017–2026 (n = 10); test B without 2021–23 keeps 13 target years in calendar order. Each takes
    Paired differences and inference's 1/n(T) weights, Daniell variance with m = floor(n^(1/3)), t(2m)
    and three-way rule.
12. **The calibration rule's inputs.** The null's 500 replications give each side's share for test B
    about zero, and for test A and test B without 2021–23 about that statistic's own mean over the
    500 replications. If either side exceeds 7.5% at t(4, 0.95), c* is the smallest critical value at
    which neither side exceeds 25 replications, computed exactly: the larger of the two sides' 26th
    largest studentised distances from the centre. Otherwise c* = t(4, 0.95), which the registration
    rounds to 2.132, and κ = c*/t(4, 0.95). Every other scenario reports its shares at test B's κ, and at
    κ = 1 beside them. *Amended below (A3).*
13. **The gain.** For the gain-matched searches the simulated expected gain at λ is −Δ̄ divided by the
    base arm's own test-B score (its 1/n(T)-weighted target-year mean), each averaged over the 1,000
    search replications, in percent. Each search, the null's included, first evaluates both ends of
    [0, 1]; if they share a sign there is no root, the scenario reads "not reached in [0, 1]" with both
    end values, and its 500 replications do not run. Otherwise it halves the bracket until it is
    narrower than 0.001 and takes the final bracket's midpoint, as registered.
14. **Order.** The null's λ₀ search, the null's 500 replications and the κ values; then the searches for
    g = 1–4; then scenarios 1–8; then the iid-e rerun of all five searches and all nine scenarios on
    the same replications and plug-in fits, whose own κ values are reported and change nothing; then
    the plug-in check.
15. **The plug-in check.** Replications 0–19 of scenarios 0 (at λ₀) and 3 (λ = 0.25), with the same
    histories and e. At each origin the fifth stream's child for that origin spawns a fit stream (split
    into starts and four chains, as model_choices.md item 4 splits arm fits) and a paths stream (U, Z,
    Z_β and an unused log-score stream, as the forecast-path seed spawns them). The fit is A0M's
    registered arm fit, convergence gate and rerun included. Forecasts follow Forecast draws (2,500
    retained draws, one antithetic pair each), β takes the registered C (the mean of C_d over the
    current origin's draws, plus each cell's var μ), and the score is item 10's with N = 5,000. An
    origin whose fit misses the gate after its rerun leaves the contrast, as Fitting's convergence rule
    says. Reported: verdict agreement with the plug-in pipeline on the same replications, the ratio of
    interval widths, and the check's own mean Δ̄ under the null. *Amended below (A4, A5).*
16. **What runs and what does not.** Only the primary contrast, A2M − A0M; the registration allows, and
    we do not run, the other candidate contrast. No replication is dropped from the plug-in pipeline.
17. **What we report.** For each scenario, the shares of "improves", "scored worse" and "this record
    can't tell", each with its Monte Carlo SE √(p(1 − p)/500), the share of intervals covering the
    scenario's mean Δ̄, that mean and its SE, and the mean gain; for each search, its λ and every step's
    bracket and value.
18. **Publication.** The data-generating fit is a fit on this paper's series. Its draws, and the power
    simulation's results and c* that rest on them, are fixed before any score by a commit of their
    SHA-256 hashes, as the registration's Order bullet requires; the files themselves are published
    with the paper's results, and each must match its committed hash.

## Amendments before the data-generating fit

*Made 14 December 2026, after the power simulation's code was reviewed and before the data-generating
fit, any arm fit on this paper's series, any power replication or any score.*

- **A1 (item 4).** The frozen simulator (`sbc.simulate`) draws u(t) before v(t) within each year; item 4
  named them in the other order. Given w(t) the two are independent, so the order changes no
  distribution, only which normals each takes. We follow the simulator.
- **A2 (replaces item 8).** β in the plug-in pipeline. Item 8 took C at the single draw θ̂(o) with no
  var μ term. That C is singular from the 2015 origin. For adjacent origins j and j + 1 scoring the same
  target, the error differences at h = 2, 3 and 4 are rows of Φ^(h − 1) applied to the same two shocks,
  and the Cayley–Hamilton theorem makes the three linearly dependent at any one Φ. Each variable's C
  loses one rank per such pair: 1 of 10 at 2015, 4 of 22 at 2018 and 8 of 38 at 2022. The residuals
  come from a different mode at each origin and do not satisfy these constraints, so A2's closed-form
  update is undefined. The registration's limits paragraph expected this C to be smaller than the real
  pipeline's, not singular.

  Reading now taken: the plug-in keeps the mode for its predictive draws and their mean (items 6 and 7).
  β's C takes its registered form, the mean of C_d over draws plus each cell's var μ, over draws from
  the Laplace approximation about the mode. At each origin, 500 draws come from N(θ̂(o), (−H)⁻¹) on the
  sampled scale. H is the registered log posterior's Hessian at θ̂(o), by second differences on the
  mixed stencil θ ± h_i e_i ± h_j e_j with h_i = ε^¼ max(1, |θ_i|), so a diagonal entry is the central
  difference at 2h_i. Curvatures below 10⁻⁸ of the largest are floored, and the count is
  recorded. Draws with spectral radius 0.98 or more are dropped, as the retained rule drops them. Each
  cell's var μ is the variance of the kept draws' predictive means at that cell's origin. The draws come
  from a fourth child of the plug-in stream, one child of it per origin, so the first three children
  (starts, predictive draws and Z_β) are unchanged.

  Evidence is a pilot on synthetic data only: unregistered stream 95, 20 replications, true parameters
  from a prior-drawn pool, `scripts/pilot_beta_covariance.py`, output in `docs/pilots/`. It compared
  six treatments of C with the registered MCMC pipeline (item 15's fits) on the same synthetic
  histories and forecasters (oracle form, λ = 0.25 and λ = 0):

  | C | Test-B Δ̄ correlation with MCMC (λ = 0.25 / 0) | Same sign as MCMC (λ = 0.25) | β posterior SD over MCMC's: range of medians |
  |---|---|---|---|
  | Single draw plus a √ε diagonal ridge | 0.873 / 0.971 | 16 / 20 | 0.00–0.02 |
  | Ridge × 10³ | 0.880 / 0.970 | 17 / 20 | 0.04–0.14 |
  | Ridge × 10⁶ | 0.945 / 0.985 | 17 / 20 | 0.60–0.72 |
  | Single draw, null space projected out | 0.898 / 0.970 | 17 / 20 | 0.09–0.22 |
  | Single draw plus delta-method var μ | 0.973 / 0.995 | 19 / 20 | 0.82–0.89 |
  | **Laplace draws (adopted)** | **0.978 / 0.997** | **20 / 20** | **0.93–0.96** |

  The last column's ranges are of medians over the 20 replications, one median for each weight
  (horizon and variable) at the 2018 and 2022 origins and each λ; single replications range more
  widely, from about 0.48 to 1.07 for the Laplace C. At λ = 0.25 the mean test-B Δ̄ was −0.087
  under the Laplace C, −0.083 under MCMC and −0.050 with the ridge. The Laplace C's smallest
  eigenvalues for CPI at 2022 match MCMC's: medians 0.0018 and 0.0017 of the largest. The limits paragraph's "plug-in estimation omits parameter uncertainty" now holds for
  the predictive draws only. The plug-in check still measures what remains. Deviation 6 in
  `data/DEVIATIONS.md` records this change.
- **A3 (item 12).** c* is the smallest critical value at which the intervals, as the inference code
  builds them at κ = c*/t(4, 0.95), count at most 25 a side. The exact value, the 26th largest
  studentised distance, is stepped up one unit in the last place at a time until the rebuilt intervals
  count at most 25 a side. Without the step, rounding could push records tied at the cutoff past the
  cap. A tied record that rounding puts across the cut can still count while the cap holds. The
  independent reference tests found this.
- **A4 (item 15).** In the plug-in check, the base form's forecaster is centred on the MCMC arm's own
  predictive mean, f = μ̂ + λ₀ (y − μ̂) + e, with the same e. The oracle form is unchanged. The null is
  a forecaster with nothing beyond the arm it is scored against. Holding the plug-in's f would carry
  the gap between the plug-in and MCMC means into δ.
- **A5 (item 15).** An origin whose fit misses the gate after its rerun leaves that replication's check
  statistics, and later origins' β is trained without its cells. If a subset is left with a target
  year that has no cells, the replication leaves that subset's comparison. The count is reported with
  every origin's gate result. In the pilot, 256 of 260 synthetic origin fits passed the gate.
- **A6 (A2).** Too few Laplace draws below the cut. A mode near a unit root can leave few of its 500
  draws below spectral radius 0.98, and A2 set no minimum. If fewer than 50 are kept, further blocks
  of 500 continue the same stream until 50 are kept or 20 blocks (10,000 draws) are drawn, and C uses
  every kept draw. If fewer than two are then kept, C uses the first 500 draws without the cut; at
  horizons of four years or less their predictive means and covariances stay finite. Each origin
  records the draws below the cut, the draws used, the blocks drawn and any uncut fallback. The report
  gives the fewest and median draws below the cut, the number of origins that drew more than one
  block, the most blocks any origin drew, and the number of fallbacks. No A2 pilot origin is
  affected: every one kept at least 462 of its first 500. A synthetic check on unregistered stream
  95 (`scripts/pilot_laplace_boundary.py`, output in `docs/pilots/`) drew true parameters with
  spectral radius between 0.95 and 0.98 and ran 200 replications through the plug-in pipeline,
  scoring the base form at λ = 0 and the oracle form at 0.25. Of 2,600 modes, 406 reached 0.98 or
  more, the largest 1.11. Forty-three kept fewer than 50 draws in their first block and drew more,
  from 2 to 20 blocks; the four that reached 20 blocks kept 30 to 45 draws. None fell back to uncut
  draws, every score was finite and no replication raised an error.

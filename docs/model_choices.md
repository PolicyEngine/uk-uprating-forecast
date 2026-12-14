# Model step: choices the registration leaves open

*Written 13 December 2026, before any fit, sampler validation run or SBC replication.* Each item names
the registration's words it reads and the reading we take. A later change to any of them goes in
`data/DEVIATIONS.md` with its date.

1. **Acceptance in the convergence gate.** "An acceptance rate between 0.15 and 0.40 after adaptation"
   (Fitting): every chain's own rate over its kept iterations must lie in [0.15, 0.40], not the pooled
   rate.
2. **What the convergence gate reads.** The gate runs on the stored (thinned) draws of the chains as run,
   before the spectral-radius discard, as B1's `fit` evaluates its gate (PolicyEngine/uk-triple-lock at
   87bb389, `src/triple_lock/b1_bayes.py:228-242`). The discard follows.
3. **Effective sample sizes and MCSEs in sampler validation.** Bulk and tail ESS and the quantile MCSE
   need chains in order, which the discard breaks. We compute them on the stored draws of the chains as
   run, on the compared quantity's scale, and the compared quantiles themselves after the discard. B1's
   stored fits lost 14 of 10,000 draws (full fit), 2 (S12) and 9 to 44 of 6,000 (the 13 refits) to it.
4. **The starting stream.** Each fit's `SeedSequence` spawns five streams: the first draws the four
   starting points (prior draws with spectral radius below 0.98, by rejection), and the other four run
   one chain each. A rerun with four times the chain length uses the same five streams.
5. **Proposal before covariance adaptation starts.** For the first 2d adaptation iterations each chain
   proposes from a fixed diagonal covariance, which the sampler's code states, scaled by its
   Robbins–Monro factor; from iteration 2d it uses its own running covariance (Haario-type).
6. **Unit gate 3's cases.** "In the 4- and 3-component cases and with the z(o) term": we run each data
   set as it is (3-component years 1994–2001, 4-component years from 2002, and z(o)), then the same data
   with every earnings reading removed and without z(o).
7. **Unit gate 4 for S5 and B1.** S5's survey series is not compiled. On each data set gate 4 runs S5
   twice: with no survey reading, and with a synthetic one, z_S(t) = s_e(t) for t from 2007 and
   z_S(o) = s_e(o − 1), which exercises the 5- and 4-component terms. B1's data sets are A1′'s at the
   2010 and 2022 origins as published; the gate records log-density differences only, never an error
   value.
8. **Unit gates 1, 3 and 4: the reference side.** It is written apart from the likelihood code, reads
   parameters by name, and evaluates every density with `scipy.stats`.

## Amendments

*13 December 2026, still before any fit.* Until a fit runs, amendments to this note go here with their
date; after that, in `data/DEVIATIONS.md`.

- **Item 6, restated.** Gate 3 runs three cases on each data set: as it is; with every earnings reading
  removed, z(o)'s included (3-component throughout and a one-component z(o) term); and as it is without
  the z(o) term.
- **Item 7, replaced for S5.** S5's survey series is now compiled (`data/compiled/s5_agents.csv`, 2007
  to 2022), so gate 4 runs S5 on each data set with its real survey readings, as the registration words
  the gate. The synthetic survey is dropped. Gate 8 compares S5's survey inputs with that table.
- **Item 5, stated.** The fixed proposal for the first 2d adaptation iterations has Cholesky factor
  0.002 I on the sampled scale, scaled by the Robbins–Monro factor (which starts at 2.38/√d). The running
  covariance from iteration 2d counts the starting state and repeated states.
- **The ESS inside the quantile MCSE.** Sampler validation's pass rule names "bulk ESS for medians, tail
  ESS for percentiles", so the quantile MCSE (Vehtari et al. 2021's Beta-quantile interval) takes the
  parameter's bulk ESS for a median and its tail ESS for the 5th and 95th percentiles, in place of the
  ESS of the quantile's indicator.
- **Sensitivity numbers s.** In the written order of the Sensitivities list, one number per listed value:
  1-3 start years 1989, 1997, 2001; 4-5 σ median 0.75, 3.0; 6 atanh ρ centred at 0.4; 7 m_e's SD 1.5;
  8-9 m_e centred at 3.5, 4.5; 10-11 β centred at 0, 1; 12 β truncated to [0, 1]; 13 β's independent
  1/n(T) likelihood; 14 the other vintage; 15 the suspended treatment (its report without 2021 shares
  the number); 16 information at EFO publication; 17 the quarterly f(o, h); 18 S3's wedge from 2011;
  19 S3's forward ending eight months later; 20 S3's September forward; 21-22 block lengths 2, 4; 23 ν
  fixed at 30; 24 the CPI-only reading; 25 the forward β mapping by target year minus origin year; 26
  the power simulation with iid e. Items 19 and 20 keep their numbers whether or not they apply.
- **ν fixed at 30.** The list's "Gaussian shocks (ν fixed at 30)" fits Student-t shocks with ν = 30, as
  the parenthesis states.
- **β's independent likelihood.** Weighting each earlier cell's log-likelihood by 1/n(T) multiplies its
  variance, the diagonal of C, by n(T); off-diagonal terms are dropped.
- **Unit gate 6's survey reading.** Gate 6 runs on each data set with that origin's survey value
  z_S(o) from the compiled table, at the fixed θ its code states.

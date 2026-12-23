# Deviations from the registration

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

## 2. Information dates: the second reading's prompt followed the first reading's results

- **Required.** The information date rule (REGISTRATION.md, Data: Information date), read by blind double
  extraction from each EFO's foreword.
- **What happened.** In the first reading both readers recorded "not stated" for the final pre-measures
  economy forecast at five origins (2010, 2014, 2016, 2021, 2022), whose forewords describe the
  pre-measures rounds without that phrase. We then wrote a second prompt that asks for each pre-measures
  round's date explicitly, and two new blind readers read those five forewords. They agree at all five.
  At 2021 and 2022 the second reading moves the date earlier than the first reading's fallback (the date the
  OBR finalised the forecast): 2021 from 26 to 8 February, 2022 from 18 March to 25 February. At 2014 and
  2016 the date does not change.
- **Containment.** `information_dates.csv` publishes both readings' dates side by side, with each date's
  quoted sentence, file and line. Chapter 2 of the 2021 document states that the forecast closed before the fourth-quarter
  labour market data came out, which agrees with 8 February. 2010's foreword gives no finalisation date: its
  date is the publication date of the OBR's pre-Budget report, 14 June 2010. Every 2010 selection (S2, S3,
  S4 and z) is the same for any date from 1 to 21 June 2010.

## 3. S2 at origin 2020: the rule note was committed after a structural check

- **Required.** Record which HM Treasury edition the rule admits before anyone reads a value.
- **What happened.** We wrote `dates/s2_origin_2020.md` at 19:46:10Z on 29 November 2026 (file time), and
  then fetched the August and December 2019 editions and converted them to text (19:46:43Z) to check whether
  each carries a medium-term table. Both do. We committed the note after that check. Nobody read a value.
- **Containment.** The note's reading (August 2019) stands as written. Its addendum records the check and
  the alternative reading.

## 4. CPI: ONS did revise some pre-1997 values

- **Required.** The vintage section: "September CPI needs no change [inferred: ONS does not revise CPI]."
- **What happened.** The inference fails for ten monthly rates from 1991 to 1996, which ONS revised in its
  19 December 2018 release (D7G7 version 38). Two of them enter the arms' inputs. September 1993 reads 3.0
  in versions 1–37 and 3.1 from version 38. January 1996, A0M's CPI reading for 1996 at every origin except
  2020 and 2021 (which read December) and at the forward origin, reads 2.7 in versions 1–37 and 2.6 from
  version 38. No month from 1997 on differs across the 132 archived versions.
- **Containment.** The as-published series takes each value's earliest archived version, here 3.0 and
  2.7. Those values are labelled "earliest available, not real time", as the Rule treats values from
  before the first contemporaneous release. The latest vintage takes 3.1 and 2.6.
  `dates/vintage_needed.csv` and `dates/missing_releases.csv` record both values.
- **Correction, 13 December 2026, before any fit.** The vintage commit of 29 November listed CPI readings
  from 2002 only, so it named September 1993 alone. A0M's CPI reading enters from its first transition
  (1994 at the primary start, 1990 under the 1989 start-year sensitivity), so `scripts/vintage_choice.py`
  now lists the CPI reading months from 1990: 107 CPI months instead of 83. The choice is unchanged.

## 5. Earliest vintage before 2010: a KAC3 vintage, not the 2005 experimental series

- **Required.** For KAC3 values before the first contemporaneous release, "the earliest published vintage
  we can find (for example the 2005 experimental back series), labelled 'earliest available, not real
  time'."
- **What happened.** The 2005 experimental series is not KAC3: its three-month growth rate measures AWE
  including arrears and is not seasonally adjusted, while KAC3 is seasonally adjusted total pay excluding
  arrears. We took instead each value's earliest vintage printed under CDID KAC3, which dates from 2010
  (`compiled/kac3_pre2010_earliest.csv`). We did not compute a three-month rate from the experimental
  seasonally adjusted levels, because the registration asks for a published vintage.
- **Containment.** The 25 values affected (May–July 2001–2009 and the October–December and
  September–November readings for 2001–2008) carry the label "earliest available, not real time". The
  registration gave the 2005 series only as an example, and under either reading no pre-2010 value is real
  time.

## 6. Power simulation: β's error covariance in the plug-in pipeline carries parameter spread

- **Required.** Power simulation: "Each replication uses plug-in estimation (posterior mode, Gaussian
  shocks, 2,000 draws per cell)", with the limit that "plug-in estimation omits parameter uncertainty, so
  C, the error covariance in β's likelihood, is smaller and β learns faster than in the real pipeline".
  A2 and A2M define C as the mean of C_d over an origin's draws plus each cell's var μ.
- **What happened.** At a single draw, C is singular from the 2015 origin, not just smaller. For
  adjacent origins scoring the same target, the error differences at h = 2, 3 and 4 are rows of
  Φ^(h − 1) applied to the same two shocks, and the Cayley–Hamilton theorem makes them dependent at any
  one Φ. The residuals, which come from a different mode at each origin, do not satisfy those
  constraints, so β's closed-form update is undefined. The code review of the power simulation found
  this on synthetic data, before any fit on this paper's series.
- **Containment.** On 14 December 2026, before the data-generating fit, any power replication or any
  score, `docs/power_choices.md` amendment A2 replaced item 8. The plug-in keeps the mode for its
  predictive draws and their mean, and builds C in its registered form over 500 draws from the Laplace
  approximation about each mode. A pilot on synthetic data compared six treatments of C with the
  registered MCMC pipeline on the same synthetic histories. The Laplace C tracked it best: test-B Δ̄
  correlations of 0.978 and 0.997, the same sign in 20 of 20 replications, and median β posterior SDs
  (each weight at the 2018 and 2022 origins) 0.93 to 0.96 of MCMC's. The plug-in check, run as
  registered, measures what remains of the approximation. Amendment A6 covers a mode near a unit root:
  when fewer than 50 of the 500 draws fall below the cut, further blocks of 500 continue the stream
  until 50 are kept or 20 blocks are drawn, and below two kept draws C uses the first 500 without the
  cut.

## 7. Terminal-gap statistics: reported in the data release, not in the paper's text

- **Required.** Secondary scores: "the rule statistics, per origin: `candidate_score` ... with C4's
  central-50% statistics and summaries". Some of these fields measure the gap after four upratings between
  the pension under today's rule and under another rule.
- **What happened.** On 23 December 2026, while drafting, we decided to leave those terminal-gap fields out
  of the paper's text and tables, because the paper compares no policies. A first scoring run had finished on
  22 December 2026. Nobody had read its results.
- **Containment.** The released score files keep every one of these fields, and the paper says where to find
  them. The paper still prints the annual-gap, lead-change and floor statistics. No verdict uses any of them.

# The signal family and its cells

*Fixed 13 December 2026, before any signal score, any arm fit or any forecast draw* (REGISTRATION.md,
"Multiplicity"). `scripts/signal_family.py` derives the cells from the compiled data and the data step's
records; `signal_family.csv` lists every cell (origin, horizon, target year) with the variables each
signal covers there. The paper prints this list.

**The family: S1, S2, S3, S4 and S5.** Every signal's data were compiled and committed before this
commit, so all five are tested and Holm's procedure runs over five. None falls outside the family.

| Signal | Cells | CPI | Earnings | Target years | Where the registration's maximum is not reached |
|---|---|---|---|---|---|
| S1, A0M's readings | 52 | 52 | 52 | 2011–2026 (16) | |
| S2, HM Treasury's average | 50 | 50 | 26 | 2011–2026 (16) | The editions selected for the 2020 and 2021 origins (August 2019 and November 2020) end at o + 3; earnings rows from the 2016 origin |
| S3, gilt-implied inflation | 24 | 24 | | 2014–2026 (13) | The curve reaches no h = 2 forward, and no h = 3 forward at the 2010 and 2019 origins (`CHECKS.md`, S3) |
| S4, Bank projections | 26 | 26 | 16 | 2011–2024 (14) | AWE at the 2015–2022 origins only, as registered; CPI cells for the 2010–2017 reports come from the Bank's later compilation, labelled |
| S5, Agents' pay survey | 52 | 52 | 52 | 2011–2026 (16) | Every origin has its year-o wave by its information date |

S2 to S4 cover the variables marked; in a cell, a variable a signal does not cover keeps A0M's marginal.
S5 changes both variables' predictives at all 52 cells.

S3's registered sensitivities have their own cell sets, from the same coverage record: the forward ending
1 May of t + 1 covers h = 2 at 8 origins, h = 3 at 12 and h = 4 at 13 (33 cells); the forward ending 1
September of t covers h = 3 at 10 and h = 4 at 13 (23 cells).

A later convergence drop removes cells as the registration's convergence gate says; it changes neither the
family nor this list.

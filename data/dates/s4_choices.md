# S4: which Bank of England numbers we read

Recorded 2026-11-29, before anyone read a projection value. We looked only at the workbook's sheet names,
row labels, interest-rate column and notes sheet.

## CPI

- **Source.** The Bank's cumulative workbook "Parameters for MPC CPI inflation projections from February
  2004" (sheet "CPI Forecast"), which ships in each report's chart-data zip from February 2018. Each report
  has two blocks: one under the constant Bank Rate (labelled with that rate) and one under market interest
  rates (labelled "Market"). The notes sheet says the market-rate projections run 13 quarters, while the
  constant-rate projections ran only 9 quarters up to May 2013.
- **Conditioning.** The market-rate block, the only one that reaches the third quarter two years ahead at
  every origin.
- **Statistic.** The "Market Mean" row, as the registration's "mean if published" requires. We use "Market
  Mode" only for a report whose mean cell is blank, and say so.
- **Cell.** The column for the third quarter of the target year, at h = 1 and 2.
- **Copy.** For each report, the earliest copy of the workbook on disk that includes it: the copy shipped
  with that report from February 2018, and the February 2018 copy for the 2010 to 2017 reports. Those eight
  rows come from a compilation the Bank published after the report, not from the report as printed, and the
  table labels them. Code compares each row in every copy that includes it and records any difference.
- **Not used.** The fan chart parameter copies elsewhere (fanplot) and the Bank's forecast evaluation package.

## AWE

- **Source.** Each report's table of indicative projections (Table 1.C or its equivalent), which prints the
  current projection beside the previous report's in parentheses.
- **Numbers.** The current report's four-quarter growth projections for the fourth quarters of t − 1 and t,
  for target year t at h = 1 and 2, exactly as printed (quarter-point fractions such as 3½), never the
  numbers in parentheses. The readers quote the table's AWE footnote, which defines the measure; a change in
  that definition is recorded, not substituted.
- **Reading.** Blind double entry by two readers, settled by a third from the source, then converted to
  decimals by code. Origins 2015 to 2022, from the reports `selections.csv` names.

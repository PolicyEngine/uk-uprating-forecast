# Checks run in the data step

Each check compares sources with each other. None compares a forecast or signal with an outturn.

## ONS archive (`scripts/compile_ons.py`)

397 archived versions of KAC3, D7G7 and CZBH. Every version parses; release dates never fall as version
numbers rise; each release month matches the month its newest data month implies; the newest month advances
by at most one month per version except at the four listed archive gaps; the 15 listed September and
February labour market versions carry the ONS calendar's dates. Four stale CSV dates are corrected, with the
evidence in the script. Last run: no problems.

## S2: transcription against HM Treasury's database of averages (`scripts/compile_s2.py`)

Two blind readers transcribed the independent-average rows of 27 editions (205 cells). They disagreed on no
value. Each cell was compared with the database's 'Independent' row for the same edition month, variable
and year, to within half a unit of the printed last decimal:

- 194 cells agree.
- 1 cell differs: the November 2017 edition's CPI for 2020. That edition was corrected on 28 November 2017,
  and no origin selects it.
- 10 cells are not in the database: the December 2019 edition's, because the database files no medium-term
  averages under December 2019.

The transcribed values stay outside this repository for now.

## S4: CPI cells across copies of the Bank's workbook (`scripts/extract_s4_cpi.py`)

All 26 cells (13 origins, h = 1 and 2) are present in the market-rate block's 'Market Mean' row. Each cell was
compared across every copy of the workbook that includes its report (five copies for reports up to February
2018, one for February 2022): no cell differs between copies. The values stay outside this repository for
now.

## S3: curve coverage (`scripts/compute_s3.py`, `dates/s3_coverage.csv`)

The Bank's implied inflation curve starts at 25 months at best (the short-end sheet's first maturity), so no
origin's curve reaches the start of an h = 2 forward, which begins about 1.8 years after the curve date. On
the selected curve dates the curve starts later still at four origins: 2.58 years (2010, 2020), 2.75 years
(2013), 2.5 years (2017) and 3.58 years (2019, the same on 28 to 31 January 2019). The primary forward
(ending 1 December of the target year) exists at:

- h = 2: no origin;
- h = 3: 11 origins (all but 2010 and 2019);
- h = 4: all 13 origins.

That gives 24 primary cells, against the registration's 39 (h = 2 to 4 at 13 origins), which it marked
"not checked: the curve's shortest maturity". The short-end and long-end sheets agree exactly at every
maturity both print on the selected dates. The forward values stay outside this repository for now.

## S4: AWE projections (`scripts/compile_s4_awe.py`)

Two blind readers read the AWE row of each report's indicative projections table (Table 5.D or 5.E to 2019,
Table 1.C from 2020) for the eight origins 2015 to 2022. They agree on every printed number the 16 cells use
(the fourth quarters of t − 1 and t, h = 1 and 2), and differ only in how they wrote column headings. The
tables define the AWE numbers as:

| Report | Definition printed |
|---|---|
| February 2015 | "Four-quarter growth rate in Q4" (footnote h); no footnote names whole-economy total pay |
| February 2016, 2017 | "Four-quarter growth in Q4 in whole-economy total pay" |
| February 2018, 2019 | "Whole-economy total pay" (footnote g), under the table's row heading "Four-quarter growth rate in Q4" |
| January 2020, February 2021, 2022 | "Four-quarter growth in whole-economy total pay in Q4. Growth rate since 2001 based on KAB9" |

The values stay outside this repository for now.

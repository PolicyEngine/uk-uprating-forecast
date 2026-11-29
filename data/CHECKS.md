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

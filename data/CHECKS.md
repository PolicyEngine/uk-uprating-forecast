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

The transcribed values are in `compiled/s2_hmt_averages.csv`. Its `rule` column marks the December 2019
edition's ten cells as an unregistered alternative, which the S2 rule cannot select.

## S4: CPI cells across copies of the Bank's workbook (`scripts/extract_s4_cpi.py`)

All 26 cells (13 origins, h = 1 and 2) are present in the market-rate block's 'Market Mean' row. Each cell was
compared across every copy of the workbook that includes its report (five copies for reports up to February
2018, one for February 2022): no cell differs between copies. The values are in `compiled/s4_cpi.csv`.

## S3: curve coverage (`scripts/compute_s3.py`, `dates/s3_coverage.csv`)

The Bank's implied inflation curve starts at 25 months (2.08 years) at best, the short-end sheet's first
maturity. No origin's curve therefore reaches the start of the primary h = 2 forward, which begins 1.5 to 1.8
years after the curve date, or of the September sensitivity's, which begins 1.3 to 1.6 years after it. The
May sensitivity's h = 2 forward begins 1.9 to 2.3 years after the curve date, and the curve covers it at 8
origins: 2011, 2012, 2014, 2015, 2016, 2018, 2021 and 2022. On the selected curve dates the curve starts
later still at five origins: 2.58 years (2010, 2020), 2.75 years (2013), 2.5 years (2017) and 3.58 years
(2019, the same on 28 to 31 January 2019). The primary forward (ending 1 December of the target year) exists
at:

- h = 2: no origin;
- h = 3: 11 origins (all but 2010 and 2019);
- h = 4: all 13 origins.

That gives 24 primary cells, against the registration's 39 (h = 2 to 4 at 13 origins), which it marked
"not checked: the curve's shortest maturity". The short-end and long-end sheets agree exactly at every
maturity both print on the selected dates. The forwards, before the wedge, are in `compiled/s3_forwards.csv`.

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

The values are in `compiled/s4_awe.csv`.

## S5: the Agents' pay survey (`scripts/compile_s5.py`)

Two blind readers read every February Agents' summary (2007–2018), February *Inflation Report* (2007–2019)
and early-year *Monetary Policy Report* (2020–2022) on disk, and recorded each figure for the expected
average pay settlement in the survey year and the earliest document that prints it. They agree on all 16
values, 2007 to 2022, and on the earliest venue except in 2018–2020, where one chose a report's web page
and the other its PDF; a third reader settled those three as one release, dated by the web page. Both
2007 venues (the Inflation Report and the Agents' summary) print 3.4% and only the month; the Inflation
Report's press notice dates it 14 February. In 2018 the Inflation Report and the Agents' summary both
print 3.1%, and only the Report prints a day. The venues the selections name (`dates/selections.csv`)
match the reading at all 13 origins, and every origin has a year-o wave on or before its information
date, so S5's cell set is all 13 origins. The series runs from the 2007 survey, which the registration
requires before S5 is tested.

Three values carry notes in `compiled/s5_agents.csv`. The February 2009 summary restates the 2008 survey
as 3.5%, against the 3.3% the February 2008 summary printed; the table keeps 3.3%, as first published.
The 2009 figure excludes respondents unsure of their settlement, and the 2011 figure is the Agents' own
estimate from answers given in ranges. The basis changes over the series, as printed. The 2007 and
2008 documents state no sector coverage (2008's survey covers firms "broadly representative of the
structure of the economy"), the 2009–2019 documents describe a survey of private sector firms, and the
2020–2022 documents state no sector coverage. The averages for 2009–2011 and 2014–2020 are stated to be
weighted by employment, from 2016 also re-weighted by sector; the 2007, 2008, 2012, 2013, 2021 and 2022
documents state no weighting for the average.

## Early KAC3 first releases, 2010–2015 (`scripts/compile_ons_early.py`, `scripts/check_earn01.py`)

ONS's KAC3 version archive starts with the October 2015 release. For the 18 January, February and September
labour market releases of 2010 to 2015, two blind readers read every document on disk (bulletin HTML or PDF,
EARN01 and A01 tables where archived). They agree on all 18 newest-period values. Five differed only as
strings ("1.4" against "1.4 per cent"), which a third reader settled. The January 2012–2015 bulletins print
the three-month figure in prose with no CDID. `check_earn01.py` reads each of those releases' own EARN01
table (Internet Archive copies of the release-dated URLs), finds the column labelled KAC3 and confirms that
its newest month is November of the year before and that its value equals the bulletin's, at all four.

The February 2010 bulletin carries a correction notice dated 18 February 2010. It corrects one figure on
page 2 ("7.67 million" to "7.69 million"), not an earnings figure, so the December 2009 reading stands as
the 17 February 2010 first release.

## The first release to carry KAC3

Both readers of the 2005–2009 documents found no release before 20 January 2010 that prints KAC3 or its
definition (seasonally adjusted, whole-economy total pay excluding arrears, three-month average on a year
earlier). We searched:

- the February and September labour market bulletins of 2005–2009, and ONS's September and December 2009
  earnings pages: they print only the Average Earnings Index;
- the experimental AWE tables (`AWE_Tables_Updated.xls`) in all nine Internet Archive captures from August
  2005 to September 2009. Their three-month growth sheet measures AWE including bonuses and arrears (the
  level sheets show arrears as an "of which" column). No capture calls it seasonally adjusted, and the
  September 2009 capture titles it "Growth rates 3-month average (not seasonally adjusted)". The August 2005
  technical article says AWE was not then seasonally adjusted;
- the experimental supplementary tables (`AWE_Supplementary_tables.xls`) in all nine captures from January
  2007 to April 2010. They give seasonally adjusted AWE including bonuses and excluding arrears, but their
  growth sheet gives monthly year-on-year rates with no three-month average, and the April 2010 capture
  has dropped the seasonally adjusted tables;
- ONS's two 2008 reconciliations of AWE with the Average Earnings Index (`Diff_AWEandAEI_inc_bonus.xls`,
  `Diff_AWEandAEI_exc_bonus.xls`, June 2008 captures): annual growth rates of AWE including arrears, or
  excluding both bonuses and arrears;
- the Internet Archive's index of `statistics.gov.uk/downloads/theme_labour/` and `/pdfdir/` for 2005–2009,
  for file names containing "awe" or "earn". We opened every such file except two. `earn1002.pdf` was first
  captured in July 2003, before ONS first released AWE in 2005. `EmpofForeignWorkersEarningsNov08.pdf` is,
  by its name, an article on foreign workers' earnings [not opened];
- the 2010 captures of the labour market historical supplement (`theme_labour/LMS_FR_HS/`), where ONS moved
  its seasonally adjusted AWE tables in March 2010. Only two of its tables were captured before 16 November
  2010: table 4 (public and private sector employment) and table 8 (usual weekly hours). Both are employment
  tables. Every other table was first captured on 16–18 November 2010, alongside `AWE_Historic.xls`.

We did not search the October and November 2009 bulletins (not archived where we looked) or the monthly LFS
datasets. Neither could hold the first release of a month the arms need: their newest months are August
and September 2009. The finding is "none found in these sources", not "none exists".

## Pre-2010 earliest vintage (`scripts/compile_kac3_pre2010.py`)

For each of the 25 needed values before November 2009, the script takes the earliest document on disk that
prints it under CDID KAC3. Table 15 of the January, February and September 2010 bulletins is read as text.
The parser requires the CDID row to start KAB9 KAC2 KAC3 and every month row to carry one number per CDID.
`AWE_Historic.xls` is read by the cell labelled KAC3. The script fails if any needed value has no source.
`scripts/vintage_choice.py` also asserts that the needed set covers the May–July values for 2001–2026, the
October–December readings for z(2002) to z(2026) and each origin's z month in every year of its history.
Its May–July 2021 row reads 8.3, first released on 14 September 2021, as the registration quotes.

## CPI (D7G7): revisions and January release dates

Across the 132 archived D7G7 versions, no month from 1997 on takes more than one value. Version 38
(19 December 2018) revised ten monthly rates from 1991 to 1996. Of the months the arms need
(`dates/vintage_needed.csv`), two are among them: September 1993 (3.0 in versions 1–37, 3.1 from version 38)
and January 1996 (2.7, then 2.6) (`DEVIATIONS.md` entry 4). CZBH (RPI) takes one value per month in every version.

ONS released the January CPI figures for 2010–2015 between 12 and 18 February of each year
(`compiled/ons_early_cpi_dates.csv`, one machine reading of each release page's "Released:" line). Each date
precedes its origin's information date, so z reads January CPI at origins 2010–2015.

## S3: the RPI–CPI wedge (`scripts/compute_s3_wedge.py`)

`compiled/s3_wedge.csv` gives each origin's wedge: the mean of (CZBH − D7G7) over the Septembers o − 10 to
o − 1, and, as the registered sensitivity, over 2011 to o − 1 at origins 2012–2022. Every September it uses
(2000–2021) takes one value in all archived versions of both series, so the as-published and latest
vintages give the same wedge; the script fails otherwise.

## Sensitivity: quarterly f(o, h), not tested on this record

The registration sets f to each origin's third-quarter CPI and second-quarter earnings growth, "from that
EFO's economy tables", and reports the sensitivity "not tested" if they cannot be compiled for all 13 origins.
We could not compile them for June 2010 from the documents we could open, and two workbooks stayed closed to
us.
- The June 2010 Budget's supplementary material (22 June 2010) prints CPI inflation for the second and fourth
  quarters only (Table 1.7A). Its CPI chart's note says forecasts are for every second quarter.
- It prints average earnings growth by year only (Table 1.8), as Annex C of the Budget does.
- The OBR's site lists two further 2010 workbooks, the Budget's forecast tables and a supplementary file dated
  22 October 2013. Our requests for them, and for the 2011–2022 economy tables through the same kind of link,
  returned "You do not have permission to access this download". We did not open any of them.

We substitute nothing, and no quarterly value was compiled for any origin.

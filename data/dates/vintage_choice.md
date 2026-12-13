# Vintage choice

We commit this before fitting any arm, as the registration's vintage Rule requires (REGISTRATION.md,
Data: Vintage). `scripts/vintage_choice.py` applies the Rule and writes the two tables this note cites.

**Choice: the as-published vintage is primary.** The latest vintage (the October 2026 releases, as
`repo/data/triple_lock_actual_inputs.csv` holds them) runs as the sensitivity. No arm mixes the two, except
the 1993–2000 national-accounts stand-in, which keeps the vintage held at 87bb389 under both.

## Why the Rule holds

- **The first release to carry KAC3.** The first we found is the labour market release of 20 January 2010,
  whose Table 15 prints CDID KAC3 with September–November 2009 as its newest period. Nothing earlier on disk
  prints KAC3 or its definition: seasonally adjusted, whole-economy total pay excluding arrears,
  three-month average on a year earlier. `data/CHECKS.md` lists the sources we searched. Values from
  November 2009 on therefore need a documented first release, and earlier ones need an earliest-vintage
  source.
- **What the arms need.** `vintage_needed.csv` lists 71 KAC3 values, derived from `selections.csv` rather
  than typed in:
  - 26 May–July values, 2001–2026, for histories, scores and the 2026 jump-off;
  - 25 October–December readings, 2001–2025, for z(2002) to z(2026);
  - 20 September–November readings, 2001–2020, because origin 2021's z falls back to that month, in every
    year of its history.
- **From November 2009 on, all 46 are documented first releases.** Two sources cover them:
  - 18 come from the January, February and September labour market releases of 2010–2015
    (`compiled/ons_early_releases.csv`). Two blind readers agree on every value. For January 2012–2015,
    whose bulletins print no CDID, each value matches the KAC3 column of that release's own EARN01 table.
  - 28 come from ONS's KAC3 version archive, each the newest month of a version whose predecessor the
    archive also holds.
- **Before November 2009, all 25 have an earliest available vintage.** Each takes the earliest document
  that prints it under CDID KAC3 (`compiled/kac3_pre2010_earliest.csv`), labelled "earliest available, not
  real time":
  - 19 come from `AWE_Historic.xls`, whose newest month is September 2010; the Internet Archive captured it
    on 18 November 2010.
  - 4 come from Table 15 of the January 2010 release, 1 from the February 2010 release and 1 from the
    September 2010 release.

**What we did not use for the earliest vintage.** The registration offers "the 2005 experimental back
series" as an example of an earliest vintage. We did not take it, because it is not KAC3: its three-month
growth rate is of AWE including arrears, not seasonally adjusted (`data/CHECKS.md`). We also did not derive
a three-month rate from the seasonally adjusted levels that the experimental supplementary tables printed
from 2006. The registration asks for a published vintage, and a rate we computed would be a substitute.
`data/DEVIATIONS.md` entry 5 records this reading.

## Missing releases

`missing_releases.csv` lists the gaps the Rule asks for, substitute months included:

- **Needed first releases not documented:** none.
- **Values before the first release to carry KAC3:** the 25 above, each with its source.
- **Releases absent from the sources:** each is listed with the reason no needed month depends on it:
  - the October and November 2009 labour market releases;
  - the 2010–2015 releases other than January, February and September;
  - the archive's two gaps, the November 2015 and October 2023 releases;
  - CPI releases before October 2015.
- **Substitute months:**
  - origin 2020 reads December CPI;
  - origin 2021 reads December CPI and the September–November KAC3 reading;
  - each origin reads its substitute month in every year of its history, in the arm's vintage.
- **Revised CPI values.** The registration infers that ONS does not revise CPI. ONS's D7G7 archive shows
  that it revised ten monthly rates from 1991 to 1996 on 19 December 2018 (version 38). Two of them are
  among the months the arms need. September 1993: the as-published series takes 3.0, from the earliest
  archived version, and the latest vintage 3.1. January 1996, A0M's CPI reading for 1996: 2.7 as
  published, 2.6 latest. No month from 1997 on differs across the 132 archived versions.
  `data/DEVIATIONS.md` entry 4 records this, with the correction of 13 December 2026: this note first
  listed CPI readings from 2002 only, and named September 1993 alone.

## How each value was read

| Values | Reading |
|---|---|
| 2010–2015 first releases | Two blind readers of each release's bulletin, PDF and tables, with a third reader to settle string differences. The January 2012–2015 values are also machine-read by CDID from EARN01. |
| Archive first releases (KAC3, D7G7) | Parsed from ONS's version CSVs (`scripts/compile_ons.py`). |
| Pre-2010 earliest vintage | One machine reading by CDID: the KAC3 column of `AWE_Historic.xls`, and the KAC3 column of Table 15, whose parser asserts the CDID row and one number per CDID on every row. |
| January CPI release dates, 2010–2015 | One machine reading of the "Released:" line of each release page (`compiled/ons_early_cpi_dates.csv`). |

Several early documents are Internet Archive captures taken after the next release, some years after
(`compiled/ons_early_captures.csv`). The January 2013 bulletin, for example, was captured on 5 May 2015.
Their URLs carry the release date, so each copy should hold that release's page, but a later silent edit
would not show. Two checks limit that risk: each release's value agrees across all of its documents, and
the January values match EARN01.

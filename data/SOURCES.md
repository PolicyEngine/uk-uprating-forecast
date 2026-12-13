# Sources and credits

`provenance/fetch.jsonl` records every file the data step fetched: URL, fetch time, size and SHA-256.
This note credits each source whose figures appear in `compiled/` and says which files stay outside the
repository.

## Office for National Statistics

- **What we use.** CPI 12-month rate (D7G7), RPI 12-month rate (CZBH) and AWE whole-economy total pay,
  three-month average growth (KAC3), in every archived version. We also use the labour market and CPI
  releases of 2005–2015, partly from Internet Archive copies.
- **Licence.** Crown copyright; the ONS publishes under the Open Government Licence v3.0. We assume the
  same licence for the archived copies.
- **Attribution.** Contains public sector information licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **Where.** We commit the CSVs, spreadsheets and pages. PDFs, zip archives and the large folders
  `.gitignore` lists stay out, and the provenance log lets anyone refetch them.

## Office for Budget Responsibility

- **What we use.** The forewords of the Economic and Fiscal Outlooks, for the information dates.
- **Licence.** Open Government Licence v3.0, logos excluded.
- **Attribution.** Contains public sector information licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **Where.** We commit the OBR's web pages. The Outlooks' PDFs and its historical database stay out, and
  the provenance log lets anyone refetch them.

## HM Treasury

- **What we use.**
  - *Forecasts for the UK economy: a comparison of independent forecasts.* The independent averages for CPI
    and average earnings in the medium-term tables of 27 editions (`compiled/s2_hmt_averages.csv`, column
    `value`). The editions of February 2010 to November 2011 come from Internet Archive copies of HM
    Treasury's former website.
  - *Database of forecasts for the UK economy* (GOV.UK). Its averages of the independent forecasters, which
    we used to cross-check the printed averages. The `database` column publishes 195 of them, unrounded.
- **Terms.** Crown copyright. All 27 editions say that their averages and ranges may be reproduced free of
  charge, if reproduced accurately and not in a misleading context. The figures of individual forecasters
  remain theirs, so this repository holds averages only. The GOV.UK page for the database says that all
  its content is available under the Open Government Licence v3.0, except where otherwise stated; it
  states no other terms.
- **Attribution.** For the database: contains public sector information licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **Where.** The editions and the database file stay outside the repository.

## Bank of England

- **S3** (`compiled/s3_forwards.csv`). One-year forwards we computed from the Bank's fitted implied
  inflation forward curves, in its daily archive; `dates/s3_forward_formula.md` fixes the formula. Each
  archive workbook credits its sources on its information sheet:
  - `GLC Inflation daily data_2005 to 2015`, used for origins 2010–2015: "Bloomberg Finance L.P., and Bank
    calculations";
  - `GLC Inflation daily data_2016 to 2024`, used for origins 2016–2022: "Bloomberg Finance L.P., Tradeweb
    and Bank calculations".

  On the Bank's yield-curve page, the caption under the implied inflation chart credits Bloomberg Finance
  L.P., Tradeweb and Bank calculations.
- **S4 CPI** (`compiled/s4_cpi.csv`). The "Market Mean" third-quarter cells of the Bank's cumulative
  workbook of MPC CPI inflation projections from February 2004 ("MPC Forecasts of Annual CPI Inflation").
  We read it from the chart-data zips of five reports (February 2018, February 2019, January 2020,
  February 2021 and February 2022) and take each report's cells from the earliest of those copies that
  includes it; every copy that includes a cell agrees on it. Rows for the 2010–2017 reports therefore come
  from the February 2018 copy, and the `label` column marks them as a later compilation, not the report as
  printed.
- **S4 AWE** (`compiled/s4_awe.csv`). As printed in each *Inflation Report* or *Monetary Policy Report*'s
  indicative projections table.
- **S5** (`compiled/s5_agents.csv`). The expected average pay settlement from each early-year Agents' pay
  survey, 2007 to 2022, as first printed: in the *Agents' summary of business conditions* (2008–2017),
  the February *Inflation Report* (2007, 2018 and 2019) or the *Monetary Policy Report* (2020–2022). The
  `venue` column names the document.
- **Copyright.** Bank of England; terms at https://www.bankofengland.co.uk/legal.
- **Where.** The Bank's files stay outside the repository.

# S3: the Bank's implied inflation curve maturity convention

Recorded 2026-11-29, before anyone opened the Bank's curve archive (see `../DEVIATIONS.md`, entry 1).

## What the documentation states

Two readers, blind to each other, read the Bank's yield-curve documentation:
- the yield-curve FAQ;
- the terminology and concepts notes;
- Anderson and Sleath, Quarterly Bulletin 1999 Q4;
- Bank Working Paper 126 (2001);
- the Quarterly Bulletin 2001 Q1 summary;
- Scholtes, Quarterly Bulletin 2002 Q1.

Each file's URL, fetch time and SHA-256 are in `../provenance/fetch.jsonl`. The files themselves stay out of this repository. Both readers classified the convention as **not stated**. The documentation never says whether a maturity on the implied inflation curve refers to the inflation-reference date or to an index-linked gilt's payment date. It defines the curve as nominal minus real instantaneous forward rates at the same horizon. It acknowledges indexation and publication lags only in general terms. Neither reader needed a settlement.

The readers also recorded these points:
- **Index.** No sentence names RPI as the published curve's index. The curve is RPI-based by implication, because its inputs are RPI-linked gilts.
- **Forwards.** The published forwards are instantaneous. The grid runs monthly to five years and half-yearly beyond.
- **Shortest maturity.** The documentation states no fixed shortest maturity. The data step will read it from the archive and list each origin's covered horizons in the signal-family commit, as the registration requires.
- **Third-party credit.** The notes thank Bloomberg, the Gilt Edged Market Makers' Association, Reuters, Tradeweb and the UK Debt Management Office for access to underlying data. That is a data-access credit, not an ownership statement over the published curves. The ruling to fetch and use the Bank's data did not address it separately; it remains open.
  *Added 29 November 2026, after the data step:* the project lead decided that the compiled forwards may be
  published. [../SOURCES.md](../SOURCES.md) credits the curves' sources as each workbook states them.

## What the registration then requires

The S3 row: "If the documentation states neither, the payment-date rule applies and the September forward joins the sensitivities." Therefore:

- **Primary:** the one-year implied inflation forward ending in December of the target year, which prices RPI inflation to September under a new-style gilt's three-month lag.
- **Sensitivities:**
  - the one-year forward ending in May of the next year (the old-style eight-month lag);
  - the one-year forward ending in September of the target year.

Each reading comes from the curve on the last business day of the month before the origin's information date. We take it less the mean of (CZBH − D7G7) over the ten Septembers to o − 1, labelled "the Bank's current estimates of past curves, not the curves as published at the time".

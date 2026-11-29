# S2 at origin 2020: which HM Treasury edition the rule admits

Recorded before anyone read a value from either 2019 edition below.

- **The rule** (REGISTRATION.md, S2 row): "the latest edition with medium-term tables (February, May,
  August or November; HM Treasury published no November 2019 edition ...) published on or before the
  origin's information date".
- **The date.** Origin 2020's information date is 18 February 2020 (`information_dates.csv`: the OBR
  finalised its UK economy forecast that day). HM Treasury first published the February 2020 edition on
  19 February 2020 at 09:30 (gov.uk), one day later, so the rule excludes it.
- **The candidates.** With no November 2019 edition, two later-2019 editions exist: August 2019 (first
  published 21 August 2019) and December 2019 (18 December 2019).
- **Our reading.** The parenthetical names the four months whose editions count. August 2019 is the latest
  listed-month edition published on or before 18 February 2020, so it is origin 2020's S2 edition if its PDF
  carries a medium-term table. December is not a listed month, so the December 2019 edition does not enter,
  whether or not it carries a medium-term table. We fetch both, record whether each carries a medium-term
  table (a structural check that reads no value), and transcribe only the August 2019 independent averages.
- **Consequence.** The February 2020 edition's values, which we saw before registration (REGISTRATION.md
  item 11), do not enter S2 at any origin. At origin 2020, S2 covers only the horizons the August 2019
  table reaches.

## Addendum: structural check (after the note was written)

Both 2019 editions carry medium-term tables (Tables M1 to M3, text lines 41 to 44 of each). The December
2019 edition is the first with medium-term tables after August [inferred: it took the slot of the
November edition HM Treasury did not publish]. A reading in which "with medium-term tables" is the operative
condition and the months only describe the usual schedule would select December 2019. The registered text
lists the months, so August 2019 stays origin 2020's S2 edition. The data step transcribes December 2019's
independent averages too, labelled as an unregistered alternative, so the paper can report the difference.

HM Treasury's own database of average forecasts files no medium-term averages under December 2019: its
2019 medium-term entries are February, May and August only (`../CHECKS.md`). That matches the listed months.

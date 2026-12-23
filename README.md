# Forecasting the State Pension's uprating inputs

This study forecasts the two inputs to the UK State Pension's annual uprating together: September CPI inflation (ONS series D7G7) and May–July growth in average weekly earnings, total pay (ONS series KAC3). It fits the pair first without the Office for Budget Responsibility's projection, then tests whether adding that projection, and other public signals, improves the forecast.

- [REGISTRATION.md](REGISTRATION.md) registers the design. We committed it before any code that fits, screens or scores.
- [LITERATURE.md](LITERATURE.md) reports the literature check; [lit/](lit/) holds its search and verification records.

- [data/](data/) holds the data step's inputs, which come before any fit. `compiled/` holds the compiled
  series and signals, and `dates/` the information dates, selections and vintage choice. `CHECKS.md` and
  `DEVIATIONS.md` record the checks and the departures from the registration, and
  [data/SOURCES.md](data/SOURCES.md) credits each source.
- [paper/](paper/) turns a scoring run into the paper's tables, figures and sentences. We wrote it and tested it
  on made-up scores (`tests/paper/`) before reading any real score.

Later commits add the analysis code and results. The registration's Changes section governs any change to what it registers.

Max Ghenis leads the study and is its corresponding author.

## Licence

MIT covers the code and the project's own text. It does not cover the third-party figures in [data/](data/):
[data/SOURCES.md](data/SOURCES.md) gives each source's terms. The analysis will import code from [PolicyEngine/uk-triple-lock](https://github.com/PolicyEngine/uk-triple-lock), which carries the AGPL-3.0, at run time.

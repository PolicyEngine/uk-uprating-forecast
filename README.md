# Forecasting the State Pension's uprating inputs

This study forecasts the two inputs to the UK State Pension's annual uprating together: September CPI inflation (ONS series D7G7) and May–July growth in average weekly earnings, total pay (ONS series KAC3). It fits the pair first without the Office for Budget Responsibility's projection, then tests whether adding that projection, and other public signals, improves the forecast.

- [REGISTRATION.md](REGISTRATION.md) registers the design. We committed it before any code that fits, screens or scores.
- [LITERATURE.md](LITERATURE.md) reports the literature check; [lit/](lit/) holds its search and verification records.

Later commits add the code, data and results. The registration's Changes section governs any change to what it registers.

Max Ghenis leads the study and is its corresponding author.

## Licence

MIT. The analysis will import code from [PolicyEngine/uk-triple-lock](https://github.com/PolicyEngine/uk-triple-lock), which carries the AGPL-3.0, at run time.

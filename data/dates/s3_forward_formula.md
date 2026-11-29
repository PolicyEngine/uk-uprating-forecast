# S3: how we compute each one-year implied inflation forward

Recorded 2026-11-29, before anyone opened the Bank's curve archive (`glcinflationddata.zip`; see
`../DEVIATIONS.md`, entry 1). It fixes the arithmetic that `s3_convention.md` leaves open.

1. **Curve date.** The last date the archive prints a curve in the calendar month before the month that
   holds the origin's information date (`selections.csv`, `s3_curve_month`).
2. **Rates used.** The instantaneous implied inflation forward rates, f(τ), in per cent a year, for maturity
   τ in years from the curve date. We take the short-end sheet's monthly grid and the long-end sheet's
   half-yearly grid together, using the short-end value wherever both print a maturity, and record the
   largest difference between the two at shared maturities. We use no spot rate, so the spot rates'
   compounding convention does not matter.
3. **Maturities.** The forward "ending in month M of year T" runs from the first day of M in year T − 1 to
   the first day of M in year T. Its end points are τ = (date − curve date) / 365.25 in days. The primary
   forward ends on 1 December of the target year. Under a new-style index-linked gilt's three-month lag, a
   payment on 1 December carries the September RPI with no interpolation weight on October, so this forward
   prices RPI from September to September. The sensitivities end on 1 May of the next year (the old-style
   eight-month lag) and on 1 September of the target year.
4. **Integration.** f is linear in τ between grid points. We integrate it exactly over [τ_start, τ_end],
   which for a piecewise linear function is the trapezoid rule on the grid points inside the interval plus
   the two interpolated end points. That gives the continuously compounded one-year rate F, in per cent.
5. **Conversion.** The forward is 100 × (exp(F / 100) − 1), an annual percentage change, the same kind of
   number as ONS's RPI 12-month rate (CZBH).
6. **Coverage.** A forward exists only if the curve prints f at a grid point at or below τ_start and at or
   above τ_end, with no blank grid point between them. Otherwise that horizon leaves the origin's cell set
   (the registration's rule for a curve that does not reach the start of the h = 2 forward), and the
   signal-family commit lists each origin's covered horizons.
7. **Wedge.** The registered wedge, the mean of (CZBH − D7G7) over the ten Septembers o − 10 to o − 1, is
   subtracted after step 5.

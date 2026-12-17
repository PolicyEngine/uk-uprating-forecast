"""ONS readings available at EFO publication (REGISTRATION.md, Data)."""

import csv

from . import inputs


def _publication(sources, origin):
    """Record the publication cutoff and its source (REGISTRATION.md, Data)."""
    path = inputs.DATA / "dates/efo_publication_dates.csv"
    sources["input_sha256"][path.name] = inputs._sha256(path)
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        (row, line), = [(r, rows.line_num) for r in rows if int(r["origin"]) == origin]
    if row["both_public_at_efo"] != "True":
        raise ValueError(f"Readings unavailable at EFO publication in {origin}")
    sources.update(
        information_date=row["efo_published"],
        information_source={
            "file": path.name, "line": str(line), "basis": "EFO publication",
            "source_url": row["source_url"],
        },
    )


def arm_data(origin, vintage, *, with_survey=False):
    """Use the same publication-time months throughout (REGISTRATION.md, Sensitivities)."""
    data = inputs.arm_data(origin, vintage, with_survey=with_survey)
    if origin not in (2020, 2021):
        return data

    # The 2022 history has the required months in this same vintage.
    full = inputs.arm_data(2022, vintage)
    n = len(data["z"])
    data.update(z=full["z"][:n].copy(), z_o=full["z"][n].copy(), z_months=full["z_months"])

    sources = data["sources"]
    _publication(sources, origin)
    reference = full["sources"]
    sources["earnings_first_release_years"] = [
        y for y in reference["earnings_first_release_years"] if y <= origin
    ]
    # Of the ONS observations, only January CPI extends into the origin year.
    survey = [r for r in sources["observations"] if r["series"] == "S5"]
    sources["observations"] = [
        r for r in reference["observations"]
        if r["year"] < origin or (r["year"] == origin and r["month"] == 1)
    ] + survey
    return data

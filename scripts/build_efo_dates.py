#!/usr/bin/env python3
"""Tabulate EFO publication and ONS first releases (REGISTRATION.md, Data)."""

import csv
from datetime import date
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_PATH = DATA / "dates" / "efo_publication_dates.csv"
UNDOCUMENTED = "not documented"

# Dates and page slugs verified on the OBR landing pages on 29 November 2026.
PUBLICATIONS = {
    2010: ("2010-06-22", "budget-2010/"),
    2011: ("2011-03-23", "economic-and-fiscal-outlook-march-2011/"),
    2012: ("2012-03-21", "economic-and-fiscal-outlook-march-2012/"),
    2013: ("2013-03-20", "economic-and-fiscal-outlook-march-2013/"),
    2014: ("2014-03-19", "economic-fiscal-outlook-march-2014/"),
    2015: ("2015-03-18", "economic-fiscal-outlook-march-2015/"),
    2016: ("2016-03-16", "economic-fiscal-outlook-march-2016/"),
    2017: ("2017-03-08", "economic-fiscal-outlook-march-2017/"),
    2018: ("2018-03-13", "economic-fiscal-outlook-march-2018/"),
    2019: ("2019-03-13", "economic-fiscal-outlook-march-2019/"),
    2020: ("2020-03-11", "economic-and-fiscal-outlook-march-2020/"),
    2021: ("2021-03-03", "economic-and-fiscal-outlook-march-2021/"),
    2022: ("2022-03-23", "economic-and-fiscal-outlook-march-2022/"),
}


def _first_releases():
    """Index documented first releases only (REGISTRATION.md, Data)."""
    releases = {}
    for table, column in (
        ("ons_first_release.csv", "earliest_archived_date"),
        ("ons_early_releases.csv", "release_date"),
        ("ons_early_cpi_dates.csv", "release_date"),
    ):
        with (DATA / "compiled" / table).open(newline="") as source:
            for row in csv.DictReader(source):
                # The early CPI table records first-release dates directly.
                if table != "ons_early_cpi_dates.csv" and row["status"] != "first release":
                    continue
                if row[column]:
                    month = f"{row['year']}-{int(row['month']):02d}"
                    releases[row["series"], month] = date.fromisoformat(row[column])
    return releases


def main(output=DEFAULT_PATH):
    """Write the publication-date comparison (REGISTRATION.md, Data)."""
    releases = _first_releases()
    with (DATA / "dates" / "selections.csv").open(newline="") as source:
        selected = {int(r["origin"]): r for r in csv.DictReader(source)}
    rows = []
    for origin, (published, page) in PUBLICATIONS.items():
        cpi = selected[origin]["z_cpi_month"]
        kac3 = selected[origin]["z_kac3_month"]
        z_cpi = releases.get(("D7G7", cpi.removesuffix(" (fallback)")))
        z_kac3 = releases.get(("KAC3", kac3.removesuffix(" (fallback)")))
        jan = releases.get(("D7G7", f"{origin}-01"))
        octdec = releases.get(("KAC3", f"{origin - 1}-12"))
        both = UNDOCUMENTED
        if jan is not None and octdec is not None:
            both = max(jan, octdec) <= date.fromisoformat(published)
        rows.append({
            "origin": origin,
            "efo_published": published,
            "source_url": f"https://obr.uk/efo/{page}",
            "z_cpi_month": cpi,
            "z_cpi_first_release": z_cpi or UNDOCUMENTED,
            "z_kac3_month": kac3,
            "z_kac3_first_release": z_kac3 or UNDOCUMENTED,
            "jan_cpi_first_release": jan or UNDOCUMENTED,
            "octdec_kac3_first_release": octdec or UNDOCUMENTED,
            "both_public_at_efo": both,
        })
    with Path(output).open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

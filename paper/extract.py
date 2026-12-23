"""Summarise what the score files leave out: fit diagnostics and forecast percentiles.

Usage: python -m paper.extract --arms <folder of draws> --out <new file>

The score files hold each forecast's mean but no percentile, and only the names of failed fits.
This script reads the sealed records and the stored paths of the two forecasts in the main
comparison, checks each against its hash and writes one sealed summary. Run it after the scores
are opened and before any draws are deleted.
"""

import argparse
import hashlib
import io
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import fit_arms
from uprating_model import records

LEVELS = (5, 10, 25, 50, 75, 90, 95)
ORDER = ("main", "seeds", "doubled", "sensitivity", "forward", "reproduction")


def group(name):
    """Place a fit in the paper's table."""
    _, cfg, arm, origin = name.split("/")
    if origin == "2026":
        return "forward", arm
    if cfg == "a1":
        return "reproduction", arm
    if cfg in fit_arms.ORIGINAL:
        return "doubled", arm
    if "-s" in cfg:
        return "sensitivity", arm
    return ("main" if cfg == "k0" else "seeds"), arm


def diagnostics(rows):
    """Collect the worst diagnostic of each group from the attempt that counted."""
    groups = defaultdict(list)
    for name, row in rows.items():
        groups[group(name)].append(row)
    result = []
    for (label, arm), members in sorted(groups.items(), key=lambda x: (ORDER.index(x[0][0]), x[0][1])):
        def values(stat):
            found = [p[stat] for row in members for p in row["diagnostics"].values()]
            if None in found:
                raise ValueError(f"undefined {stat} in {label} {arm}")
            return found

        accept = [a for row in members for a in row["accept"]]
        total = sum(4 * (row["kept"] // row["thin"]) for row in members)
        result.append({
            "group": label, "arm": arm, "fits": len(members),
            "reruns": sum(row["rerun"] for row in members),
            "rerun_passed": sum(row["rerun"] and row["passed"] for row in members),
            "failed": sum(not row["passed"] for row in members),
            "failed_names": sorted(name for name in rows if group(name) == (label, arm)
                                   and not rows[name]["passed"]),
            "worst_rhat": max(values("rhat")), "smallest_ess_bulk": min(values("ess_bulk")),
            "smallest_ess_tail": min(values("ess_tail")), "acceptance": [min(accept), max(accept)],
            "share_discarded": 1 - sum(row["retained"] for row in members) / total,
        })
    return result


def percentiles(pairs):
    """Equally weighted percentiles by horizon and input."""
    paths = pairs.reshape(-1, pairs.shape[-2], 2)
    found = np.percentile(paths, LEVELS, axis=0, method="linear")
    return {str(i + 1): {v: {f"p{q:02}": float(found[j, i, k]) for j, q in enumerate(LEVELS)}
                         for k, v in enumerate(("cpi", "earnings"))} for i in range(paths.shape[1])}


def run(arms, out):
    """Verify every file read against the manifest, then write one new sealed file."""
    arms, out = Path(arms).resolve(), Path(out).resolve()
    if out.exists() or out.is_relative_to(arms):
        raise ValueError("--out must be a new file outside the folder of draws")
    raw = (arms / "manifest.sha256").read_bytes()
    files = dict(reversed(line.split("  ./")) for line in raw.decode().splitlines())

    def read(name):
        data = (arms / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError(f"checksum mismatch in {name}")
        return data

    def record(name):
        return records.verified(read(name + ".json"), name)

    fits = {name.removesuffix(".json"): record(name.removesuffix(".json")) for name in files
            if re.fullmatch(r"fits/[^/]+/[^/]+/\d{4}\.json", name)}
    forecasts = {}
    for cfg in ("k0", "k0d"):
        for arm, folder in (("A0M", f"paths/{cfg}/A0M"), ("A2M", f"combos/{cfg}/measured/A2M")):
            table = {}
            for origin in range(2010, 2023):
                name = f"{folder}/{origin}"
                if name + ".json" in files:
                    pairs = np.load(io.BytesIO(read(fit_arms._array_files(name)["pairs"])),
                                    allow_pickle=False)
                    table[str(origin)] = percentiles(pairs)
            if table:
                forecasts.setdefault(cfg, {})[arm] = table
    return records.write(out, {"manifest": hashlib.sha256(raw).hexdigest(), "fits": diagnostics(fits),
                               "forecasts": forecasts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arms", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    given = parser.parse_args()
    run(given.arms, given.out)

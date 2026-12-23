"""Turn a finished scoring run into the paper's numbers (REGISTRATION.md, Outputs).

Nothing here computes a score. It follows the scorer's own pointers to the row each verdict rests
on, checks that every file came from one run and renders numbers and registered sentences. This
file sits outside src/ and scripts/ because the scorer refuses a checkout whose code there differs
from the code that drew the forecasts.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from uprating_model import contrasts as registered
from uprating_model import records
from uprating_model.inference import VERDICTS

PRIMARY = "A2M-A0M"
EX_2021 = PRIMARY + "_ex_2021"
FILES = ("scores", "beta", "contrasts", "forward", "provenance")
SUBSETS = ("test_b", "test_b_ex_2021_23", "test_a")
TREATMENTS = {"measured": "8.3% outturn", "suspended": "2021 pay set aside"}
VARIABLES = {"cpi": "CPI", "earnings": "pay"}
SECONDARY = ("A2-A0", "A1prime-A0M", "A1prime-A0", "A2M_beta1-A0M", "A2_beta1-A0",
             "A1prime-A2M_beta1")
SIGNALS = ("S1", "S2", "S3", "S4", "S5")
IMPROVES, WORSE, CANT_TELL = VERDICTS
WITHOUT, LATE = "without 2021 to 2023", "on the 2016 to 2022 origins"
MISSING = "not available"
NAMES = {
    "S1": "the latest ONS readings", "S2": "HM Treasury's average of independent forecasts",
    "S3": "gilt-implied inflation", "S4": "the Bank of England's projections",
    "S5": "the Bank of England Agents' pay survey",
}
SELECTED = "(which we chose because they had done well on much of this record)"


def number(x, places=2):
    """Print a true minus sign and never a negative zero."""
    return MISSING if x is None else f"{x:z.{places}f}".replace("-", "−")


def p_value(x):
    """Print three decimals, and never a p-value of zero."""
    return "<0.001" if x is not None and x < 0.0005 else number(x, 3)


def part(row):
    """Print the 2021-23 part at the precision of the row's own interval."""
    stat = row["subsets"]["test_b"]
    return number(row["part_2021_23"], 2 if stat["low"] is None else places(stat["low"], stat["high"]))


def percent(x, places=0, sign=False):
    """Print a fraction as a per cent."""
    if x is None:
        return MISSING
    return ("+" if sign and round(100 * x, places) > 0 else "") + number(100 * x, places) + "%"


def places(low, high):
    """Use more decimals if an end that isn't zero would print as zero, as the scorer does."""
    result = 2
    while any(x and round(x, result) == 0 for x in (low, high)):
        result += 1
    return result


def mean(stat):
    """Print a difference at its interval's precision."""
    if stat["low"] is None:
        return number(stat["statistic"])
    return number(stat["statistic"], places(stat["low"], stat["high"]))


def interval(stat):
    """Print the two ends of a 90% interval, or why there is none."""
    if stat["low"] is None:
        return f"{MISSING}: {stat['reason']}"
    p = places(stat["low"], stat["high"])
    return f"{number(stat['low'], p)} to {number(stat['high'], p)}"


def span(pair, word="and"):
    """Print a range of means."""
    if pair[0] is None:
        return MISSING
    p = places(*pair)
    return f"{number(pair[0], p)} {word} {number(pair[1], p)}"


def outcome(stat):
    """Print one of the three registered outcomes, or why there is none."""
    return stat["outcome"] or f"{MISSING}: {stat['reason']}"


def listing(items, word="and"):
    """Join names in a sentence."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {word} " + items[-1]


def _found(result):
    return {IMPROVES: "the outcome was “improves”", WORSE: "the outcome was “scored worse”",
            CANT_TELL: "the record can't tell"}[result]


def holds_clause(subsets, holds):
    """Say whether the verdict holds on both subsets and, where it doesn't, what each gave."""
    keys = {WITHOUT: "test_b_ex_2021_23", LATE: "test_a"}
    kept = [name for name, key in keys.items() if holds[key]]
    lost = [name for name, key in keys.items() if holds[key] is False]
    unknown = [name for name, key in keys.items() if holds[key] is None]
    where = [f"{name}, where {_found(subsets[keys[name]]['outcome'])}" for name in lost]
    if not unknown:
        if len(kept) == 2:
            return f"the verdict holds {WITHOUT} and {LATE}"
        if kept:
            return f"the verdict holds {kept[0]} but not {where[0]}"
        return f"the verdict holds neither {where[0]}, nor {where[1]}"
    if len(unknown) == 2:
        return f"the verdict can't be checked {WITHOUT} or {LATE}"
    if kept:
        return f"the verdict holds {kept[0]} and can't be checked {unknown[0]}"
    return f"the verdict does not hold {where[0]}, and can't be checked {unknown[0]}"


def untested(row):
    """Why a comparison has no outcome."""
    return row["drop_reason"] or row["subsets"]["test_b"]["reason"]


class Results:
    """One scoring run, with the pointers each statistic's own check selects."""

    def __init__(self, files, extracts=None, agreement=None):
        self.scores, self.beta, self.contrasts, self.forward, self.provenance = (
            files[name] for name in FILES)
        self.extracts, self.agreement = extracts, agreement
        self.check = self.contrasts["monte_carlo"]
        item = self.check["measured"][PRIMARY]["energy"]
        if item["reported"] is None:
            raise ValueError(f"no main verdict yet: {item['reason']}")
        self.primary = self.follow(item["result"])
        if not self.primary["verdict_bearing"]:
            raise ValueError("the main verdict's pointer leads to a row that carries no verdict")
        self.primary_cfg = item["cfg"]
        self.verdict = self.primary["subsets"]["test_b"]["outcome"]
        if self.verdict not in VERDICTS:
            raise ValueError("the main comparison has no outcome")
        self.failed = self.provenance["failed_fits"]
        if agreement is not None:
            self._check_agreement()

    def _check_agreement(self):
        """Every set of draws behind a printed verdict needs its own clean check (Outputs)."""
        used = {"k0"} | {item["cfg"] for table in self.check.values() for entry in table.values()
                         for item in entry.values() if item.get("cfg")}
        if missing := used - self.agreement.keys():
            raise ValueError(f"the second program has not checked {', '.join(sorted(missing))}")
        for cfg, row in self.agreement.items():
            if row["disagreements"]:
                raise ValueError(f"the two programs disagree on {cfg}")

    @classmethod
    def load(cls, folder, extracts=None, agreement=()):
        """Read sealed files from one run. Every path is the caller's; there is no default.

        agreement lists the second program's files, one for each set of draws it checked.
        """
        folder = Path(folder)
        files = {name: records.load(folder / f"{name}.json") for name in FILES}
        if len({(f["run"], json.dumps(f["identity"], sort_keys=True), f["doubled"])
                for f in files.values()}) != 1:
            raise ValueError("the score files come from different runs")
        draws = files["provenance"]["manifest_sha256"]
        summary = records.load(extracts) if extracts else None
        if summary and summary["manifest"] != draws:
            raise ValueError("the extracts and the scores rest on different draws")
        scores = hashlib.sha256((folder / "manifest.sha256").read_bytes()).hexdigest() if agreement else ""
        checked = {}
        for row in map(records.load, agreement):
            if row["manifest"] != draws or row["identity"]["scores_manifest"] != scores:
                raise ValueError("the second program checked different draws or scores")
            checked[row["identity"]["cfg"]] = row
        return cls(files, summary, checked or None)

    def follow(self, pointer):
        """Resolve a list such as [k0, measured, A2M-A0M, energy]."""
        row = self.contrasts
        for key in pointer:
            row = row[key]
        return row

    def energy(self, t, name):
        """Use the main verdict's draws for the main comparison, the original draws elsewhere."""
        if (t, name) == ("measured", PRIMARY):
            return self.primary
        return self.contrasts["k0"][t][name]["energy"]

    def log(self, t, name):
        """Use the draws that this log-score difference's own check selects."""
        item = self.check[t][name]["log"]
        if item["reported"] is None:
            raise ValueError(f"no log score yet for {name}: {item['reason']}")
        return self.follow(item["result"])

    def primary_share(self, field="statistic"):
        """The main difference over the OBR-free forecast's mean score; negative is a gain."""
        return self.primary["subsets"]["test_b"][field] / self.primary["comparator"]["mean"]

    # Sentences

    def _details(self, name, stat, clause, extra=()):
        p = places(stat["low"], stat["high"])
        values = [number(stat[k], p) for k in ("statistic", "low", "high")]
        lead = "mean score difference {}, 90% interval {} to {}".format(*values)
        return lead, f"({'; '.join([lead, *extra, clause])})"

    def _sentence(self, name, row, decision, extra=()):
        stat, result = row["subsets"]["test_b"], decision["subsets"]["test_b"]["outcome"]
        words = registered._wording(name, result)
        lead, details = self._details(name, stat, holds_clause(decision["subsets"], decision["holds"]),
                                      extra)
        if row["sentence"] is None or not row["sentence"].startswith(f"{words} ({lead}"):
            raise ValueError(f"{name}'s sentence differs from the scorer's")
        return f"{words} {details}"

    def primary_sentence(self):
        """The registered sentence, with the paper's names for the two subsets."""
        return self._sentence(PRIMARY, self.primary, self.primary)

    def signal_sentence(self, s):
        """Follow Holm's outcome, or say that the signal could not be tested."""
        row = self.energy("measured", s)
        if row["holm"]["subsets"]["test_b"]["outcome"] is None:
            reason = untested(row)
            return f"We could not test {NAMES[s]} on this record ({reason})"
        return self._sentence(s, row, row["holm"],
                              ("verdict after Holm's adjustment over the five signals",))

    def secondary_sentence(self, name, t):
        """One of twelve unadjusted sentences."""
        row = self.energy(t, name)
        if row["subsets"]["test_b"]["outcome"] is None:
            return f"We could not make this comparison on this record ({untested(row)})"
        extra = (("with the 2021 earnings outturn set to that year's CPI, as the law applied it",)
                 if t == "suspended" else ())
        return self._sentence(name, row, row, extra)

    def signal_outcomes(self):
        """Holm's outcome for each signal, None if untested."""
        return {s: self.energy("measured", s)["holm"]["subsets"]["test_b"]["outcome"]
                for s in SIGNALS}

    def signals_summary(self):
        """One clause that names every signal, for the abstract, introduction and conclusion."""
        found = self.signal_outcomes()

        def names(result):
            return listing(NAMES[s] + (f" {SELECTED}" if s == "S1" else "")
                           for s in SIGNALS if found[s] == result)

        parts = []
        have = set(found.values())
        if IMPROVES in have:
            better = [s for s in SIGNALS if found[s] == IMPROVES]
            word = "each" if len(better) > 1 else "them" if better[0] in ("S1", "S4") else "it"
            parts.append(f"{names(IMPROVES)} improved the forecast we compared {word} with")
        if WORSE in have:
            parts.append(f"{names(WORSE)} scored worse")
        if CANT_TELL in have:
            parts.append("the record can't tell for any of them" if have == {CANT_TELL} else
                         f"for {names(CANT_TELL)} the record can't tell")
        if None in have:
            parts.append(f"we could not test {names(None)}")
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]

    def signals_count(self):
        """How many of the five got each outcome, as a sentence."""
        words = ("none", "one", "two", "three", "four", "all five")
        count = Counter(self.signal_outcomes().values())
        parts = [f"{words[count[IMPROVES]]} of the five signals improved the forecast we compared "
                 f"{'them' if count[IMPROVES] > 1 else 'it'} with" if count[IMPROVES] != 5 else
                 "all five signals improved the forecasts we compared them with",
                 f"{words[count[WORSE]]} scored worse"]
        text = f"After Holm's adjustment, {parts[0]} and {parts[1]}."
        if count[CANT_TELL] == 5:
            text += " For all five, the record can't tell."
        elif count[CANT_TELL]:
            text += f" For {words[count[CANT_TELL]]}, the record can't tell."
        if count[None]:
            text += f" We could not test {words[count[None]]}."
        return text

    def seed_sets(self):
        """How the main comparison came out under each set of seeds behind the reported verdict."""
        item = self.check["measured"][PRIMARY]["energy"]
        found = item[item["reported"]]["outcomes"]
        count = Counter(found)
        words = {None: "with no outcome", IMPROVES: "“improves”", WORSE: "“scored worse”",
                 CANT_TELL: "“can't tell”"}
        if len(count) == 1:
            return f"{words[found[0]]} under all five"
        numbers = ("", "one", "two", "three", "four")
        return listing(f"{words[key]} under {numbers[n]}" for key, n in count.most_common())

    def doubling(self):
        """Which statistics triggered doubling, and which draws each reported statistic uses."""
        checks = [(t, name, metric, item) for t, table in self.check.items()
                  for name, entry in table.items() for metric, item in entry.items()]
        over = [row for row in checks if row[3]["original"]["exceeded"]]
        logs = [row for row in checks if row[2] == "log"]
        main = self.check["measured"][PRIMARY]["energy"]["original"]
        text = (f"The main difference had a standard deviation of {number(main['sd'], 4)} across the "
                f"sets, against a limit of {number(main['limit'], 4)}. "
                if main["sd"] is not None else f"The main check could not run: {main['reason']}. ")
        n = sum(row[2] == "log" for row in over)
        text += (f"Of the {len(logs)} log-score differences, {n if n else 'none'} went over "
                 f"{'its limit' if n in (0, 1) else 'their limits'}. ")
        if not over:
            return text + "We did not double, and every number uses the original draws."
        if self.primary_cfg == "k0d":
            text += "So we doubled. " if n else "We doubled because the main difference went over. "
            text += ("The main comparison with 2021 pay growth at 8.3%, its two rows with a fixed and a "
                     "bounded weight, its learned weights and the forecasts we chart for it use "
                     "the doubled draws")
            text += ("; so does each log-score difference that went over its limit. " if n else ". ")
            text += "Every other number uses the original draws."
        else:
            text += ("So we doubled. Each log-score difference that went over its limit uses the doubled "
                     "draws, and every other number uses the original ones.")
        still = [row for row in over if row[3]["doubled"]["exceeded"]]
        if still:
            how = (("it was" if len(over) == 1 else f"all {len(over)} were") if len(still) == len(over)
                   else f"{len(still)} of those {len(over)} {'was' if len(still) == 1 else 'were'}")
            text += (f" After doubling, {how} still over; we registered one doubling "
                     "only and report them as they stand.")
        return text

"""Which values may go through without a person.

The rule is a promise: "of the values that nobody checks, at most 1% are wrong".
The limit on the sureness is chosen on labelled documents, with room for bad luck.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .fields import GROUP, HEADER, amount, plausible
from .score import match_items, right_header

# Every ad order names the station that sends the ads, so a blank is a miss and not a fact.
ALWAYS_PRINTED = {"property"}


def upper_bound(wrong, count, risk=0.05):
    """The highest true error rate that still fits `wrong` out of `count` (Clopper-Pearson)."""
    if wrong >= count:
        return 1.0
    return float(beta.ppf(1 - risk, wrong + 1, count - wrong))


def lower_bound(wrong, count, risk=0.05):
    """The lowest true error rate that still fits `wrong` out of `count`."""
    return float(beta.ppf(risk, wrong, count - wrong + 1)) if wrong else 0.0


def choose_limit(sure, right, allowed=0.01, risk=0.05, steps=200):
    """The lowest sureness at which the promise still holds, or None.

    Goes from the strictest limit down and stops at the first one that fails. Trying
    all limits and keeping the best would find one that only looks good by luck.
    """
    sure, right = np.asarray(sure), np.asarray(right, dtype=bool)
    best = None
    order = np.sort(sure)[::-1]
    order = order[order > 0]  # a sureness of 0 never passes
    least = int(np.ceil(np.log(risk) / np.log(1 - allowed)))  # fewer can never prove it
    if len(order) < least:
        return None
    for count in np.unique(np.linspace(least, len(order), steps).astype(int)):
        limit = order[count - 1]
        inside = sure >= limit
        if upper_bound(int((~right[inside]).sum()), int(inside.sum()), risk) > allowed:
            break
        best = float(limit)
    return best


@dataclass
class Case:
    """One value or one line that is either approved or shown to a person."""

    document: str
    field: str
    text: str
    sure: float
    right: bool = False


def blocked(reading, field):
    """Why a header value must go to a person, however sure the reader is. Empty when no rule stops it.

    The service and every measurement use this one function, so that both follow the same rules.
    """
    value = reading.header[field]
    if field == "gross_amount" and sums_agree(reading) is False:
        return "lines do not add up"
    if not plausible(field, value.text):
        return "looks wrong" if value.text else "not found"
    return "" if value.agreed else "readers differ"


def cases(document, reading):
    """Every decision in one document, with the labels' verdict."""
    result = []
    for name in HEADER:
        value = reading.header[name]
        right = right_header(document, name, value.text)
        sure = 0.0 if blocked(reading, name) else value.sure  # 0 never passes
        result.append(Case(document.name, name, value.text, sure, right))
    lines = [{k: v.text for k, v in i.values.items()} for i in reading.items]
    for item, line, right in zip(
        reading.items, lines, match_items(lines, document.items), strict=True
    ):
        result.append(Case(document.name, "line_item", " | ".join(line.values()), item.sure, right))
    return result


def line_amounts(reading):
    return [amount(i.values["sub_amount"].text) for i in reading.items if "sub_amount" in i.values]


def sums_agree(reading):
    """Do the lines add up to the total? None when there is nothing to compare."""
    total, parts = amount(reading.header["gross_amount"].text), line_amounts(reading)
    if total is None or not parts or None in parts:
        return None
    return abs(sum(parts) - total) < 0.01 * len(parts) + 0.01


def amounts_proved(reading):
    """Two or more line amounts that add up to the total prove each other.

    One amount proves nothing: a reader that takes the total for a line would always be right.
    """
    return len(line_amounts(reading)) > 1 and sums_agree(reading) is True


def outcome(found, limit):
    """What happens at this limit: share approved, and how many of those are wrong."""
    passed = [c for c in found if limit is not None and c.sure >= limit]
    wrong = sum(not c.right for c in passed)
    return {
        "cases": len(found),
        "approved": len(passed) / max(len(found), 1),
        "passed": len(passed),
        "wrong": wrong,
        "error": wrong / max(len(passed), 1),
        "error_at_most": upper_bound(wrong, len(passed)) if passed else 1.0,
    }


def decide(reading, limits):
    """Every value with the reason why a person must see it: (line, field, value, sure, why).

    An empty reason means that the value passes. `limits` has the lowest sureness per group, for a
    reading that does not bring its own.
    """
    limits = limits if reading.limits is None else reading.limits
    rows = [(None, f, reading.header[f], reading.header[f].sure, GROUP[f]) for f in HEADER]
    for line, item in enumerate(reading.items):
        rows += [(line, f, value, item.sure, "lines") for f, value in item.values.items()]
    sums, proved, decided = sums_agree(reading), amounts_proved(reading), []
    for line, field, value, sure, group in rows:
        if not reading.known and field in ALWAYS_PRINTED and not value.text:
            why, sure = "not found", 0.0  # both readers can miss the same place on a new form
        elif not reading.known:
            why = "new form"  # there the reader is often sure and wrong
        elif line is not None and sums is False:
            why = "lines do not add up"
        elif line is None and blocked(reading, field):
            why = blocked(reading, field)
        elif field == "sub_amount" and proved and limits.get("numbers") is not None:
            why = ""  # no sureness needed: a wrong amount would break the sum
        elif limits.get(group) is None:
            why = "always checked"
        else:
            why = "" if sure >= limits[group] else "not sure enough"
        decided.append((line, field, value, sure, why))
    return decided

"""Compare a reading with the labels: the benchmark's F1, and right or wrong per value."""

import numpy as np

from .fields import HEADER, ITEM, same

NAMES = [*HEADER, "line_item"]


def right_header(document, name, text):
    """Is this header value right? An empty text is right when the document has no such field."""
    wanted = document.header.get(name)
    if not wanted or not text:
        return not wanted and not text
    return any(same(name, text, other) for other in wanted)


def same_item(found, wanted):
    """The benchmark counts a line only when it has the same fields and all of them match."""
    return found.keys() == wanted.keys() and all(same(n, found[n], wanted[n]) for n in wanted)


def match_items(found, wanted):
    """Pair each labelled line with at most one found line. Returns right/wrong per found line."""
    left, right = list(wanted), []
    for item in found:
        k = next((k for k, w in enumerate(left) if same_item(item, w)), None)
        right.append(k is not None)
        if k is not None:
            left.pop(k)
    return right


def _f1(right, found, wanted):
    if not right:
        return 0.0
    return float(2 * right / (found + wanted))


def counts(document, header, items):
    """Right, found and labelled values of one document: a table with one row per name in NAMES."""
    table = np.zeros((len(NAMES), 3))
    for row, name in zip(table, HEADER, strict=False):
        text = header.get(name)
        row[:] = (
            bool(text) and right_header(document, name, text),
            bool(text),
            name in document.header,
        )
    table[-1] = sum(match_items(items, document.items)), len(items), len(document.items)
    return table


def summary(table):
    """F1 per name, and the benchmark's averages, from added-up counts."""
    each = {n: _f1(*row) for n, row in zip(NAMES, table, strict=True)}
    return {
        **each,
        "macro": sum(each.values()) / len(NAMES),
        "micro": _f1(*table.sum(0)),
        "header": _f1(*table[:-1].sum(0)),
    }


def f1(documents, readings):
    """`readings` has, by document name, (header texts, list of line items as dicts)."""
    return summary(sum(counts(d, *readings.get(d.name, ({}, []))) for d in documents))


def item_fields_f1(documents, readings):
    """How often single values inside lines are right, whatever line they were put in."""
    result = {}
    for name in ITEM:
        right = found = wanted = 0
        for document in documents:
            left = [i[name] for i in document.items if name in i]
            texts = [i[name] for i in readings.get(document.name, ({}, []))[1] if name in i]
            wanted, found = wanted + len(left), found + len(texts)
            for text in texts:
                k = next((k for k, w in enumerate(left) if same(name, text, w)), None)
                if k is not None:
                    right += 1
                    left.pop(k)
        result[name] = _f1(right, found, wanted)
    return result

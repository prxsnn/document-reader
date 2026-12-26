"""The text a vision model writes for one page, and how to read it back.

    advertiser: Future Forward
    agency: -
    ...
    lines:
    WTAE | 6-7am News | 10/13/20 | 10/19/20 | $5,400.00

Plain rows need fewer tokens than JSON, and a page that is cut off half-way
still gives every row before the cut. A dash says "not on this page", so the
model also gives a chance for "there is none".
"""

from .fields import HEADER, ITEM
from .read import Item, Reading, Value, choose

NONE = "-"
PROMPT = (
    "This is one page of an invoice or contract for TV advertising. Copy these fields exactly as "
    "printed, one per row. Write - when a field is not on this page.\n"
    + "\n".join(f"{name}: {about}" for name, (_, about) in HEADER.items())
    + "\nThen write `lines:` and one row for every line item in the table, in the order printed:\n"
    + " | ".join(ITEM)
    + "\n"
    + "\n".join(f"{name}: {about}" for name, (_, about) in ITEM.items())
    + "\nWrite only the rows, no other words."
)


def _clean(text):
    return " ".join(text.replace("|", "/").split())


def write_page(document, page):
    """The right answer for one page, for training."""
    here = {}
    for name, item, spans in document.marks:
        words = [
            i for i, (a, b) in enumerate(page.spans) if any(a < end and b > at for at, end in spans)
        ]
        if words:
            here.setdefault((name, item), words[0])
    rows = []
    for name in HEADER:
        found = (name, None) in here
        rows.append(f"{name}: {_clean(document.header[name][0]) if found else NONE}")
    rows.append("lines:")
    items = {}
    for (_, item), first in here.items():
        if item is not None:
            items[item] = min(first, items.get(item, first))
    for item in sorted(items, key=items.get):
        values = document.items[item]
        rows.append(" | ".join(_clean(values.get(name, NONE)) for name in ITEM))
    return "\n".join(rows)


def sure_of(start, end, pieces):
    """The chance of the least sure token inside text[start:end]."""
    return min((p for a, b, p in pieces if a < end and b > start and b > a), default=0.0)


def read_page(text, pieces, number=0):
    """Read the model's text back. `pieces` has (start, end, chance) for every token.

    Returns ({field: Value}, [Item]).
    """
    header, items, at, in_lines = {}, [], 0, False
    for row in text.split("\n"):
        start, at = at, at + len(row) + 1
        if row.strip().lower() == "lines:":
            in_lines = True
        elif not in_lines and ":" in row:
            name = row.split(":")[0].strip()
            if name in HEADER and name not in header:
                begin = start + row.index(":") + 1
                header[name] = _value(row[row.index(":") + 1 :], begin, pieces, number)
        elif in_lines and row.count("|") == len(ITEM) - 1:
            values, begin = {}, start
            for name, cell in zip(ITEM, row.split("|"), strict=True):
                value = _value(cell, begin, pieces, number)
                begin += len(cell) + 1
                if value.text:
                    values[name] = value
            if values:
                items.append(Item(values, number))
    return header, items


def _value(cell, begin, pieces, number):
    text = cell.strip()
    start = begin + len(cell) - len(cell.lstrip())
    # The next character (a row end or a bar) shows that the model was done.
    sure = sure_of(start, start + max(len(text), 1) + 1, pieces)
    return Value("" if text == NONE else text, sure, number)


def reading_of(written):
    """One Reading from what the vision model wrote: [(text, pieces), ...], one per page."""
    found = join_pages([read_page(text, pieces, n) for n, (text, pieces) in enumerate(written)])
    found.readers = "the vision model"
    return found


def join_pages(pages):
    """One Reading from the pages of a document: [(header, items), ...]."""
    header = {}
    for name in HEADER:
        seen = [page[name] for page, _ in pages if name in page]
        found = [v for v in seen if v.text]
        absent = min([v.sure if not v.text else 1 - v.sure for v in seen], default=0.0)
        header[name] = choose(name, found, absent)
    return Reading(header, [item for _, items in pages for item in items])

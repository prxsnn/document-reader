"""Two readers that work differently: one sees words and places, one sees the picture.

They seldom make the same mistake, so agreement is a strong sign that a value is right.
"""

import re
from copy import deepcopy
from functools import lru_cache

from .fields import HEADER, same
from .read import Item, Reading, Value


def printed(value, pages):
    """Is the text really on its page? Finds invented values. Returns the box or None."""
    page = pages[value.page] if value.page < len(pages) else None
    wanted = _letters(value.text)
    if page is None or not wanted:
        return None
    words = _all_letters(tuple(page.words))
    for start in range(len(words)):
        text = ""
        for end in range(start, min(start + 25, len(words))):
            text += words[end]
            if text == wanted:
                box = page.boxes[start : end + 1]
                return (*box[:, :2].min(0).tolist(), *box[:, 2:].max(0).tolist())
            if not wanted.startswith(text):
                break
    return None


def _letters(text):
    return re.sub(r"[^0-9a-z]", "", text.lower())


@lru_cache(maxsize=32)
def _all_letters(words):
    return [_letters(w) for w in words]


def _both(name, first, second):
    """One value from two. Agreement helps, a difference sends it to a person."""
    if same_value(name, first.text, second.text):
        sure = 1 - (1 - first.sure) * (1 - second.sure)
        # The benchmark forgives a swapped day and month, or three letters of an address. Passing does not.
        agreed = _letters(first.text) == _letters(second.text)
        return Value(first.text, sure, first.page, first.box, first.others, first.place, agreed)
    best, other = (first, second) if first.sure >= second.sure else (second, first)
    others = [(other.text, other.sure), *best.others]
    sure = best.sure * (1 - other.sure)
    return Value(best.text, sure, best.page, best.box, others, best.place, agreed=False)


def same_value(name, a, b):
    return (not a and not b) or (bool(a and b) and same(name, a, b))


def combine(small, vision, pages):
    """A Reading from both. The vision model decides which lines exist."""
    vision = deepcopy(vision)
    for value in [
        *vision.header.values(),
        *(v for i in vision.items for v in i.values.values()),
    ]:
        if value.text:
            box = printed(value, pages)
            value.box = box or ()
            if box is None:
                value.sure *= 0.5  # not found among the printed words
    header = {n: _both(n, small.header[n], vision.header[n]) for n in HEADER}
    left, items = list(small.items), []
    for item in vision.items:
        near = [i for i in left if i.page == item.page]
        twin = max(near, key=lambda i: _shared(i, item), default=None)
        if twin is None or _shared(twin, item) * 2 <= len(item.values):
            items.append(item)  # only one reader saw this line
            continue
        left.remove(twin)
        values = {}
        for name in item.values.keys() | twin.values.keys():
            a, b = twin.values.get(name), item.values.get(name)
            values[name] = _both(name, a, b) if a and b else (a or b)
        items.append(Item(values, item.page))
    return Reading(header, items)


def _shared(a, b):
    return sum(n in b.values and same(n, v.text, b.values[n].text) for n, v in a.values.items())

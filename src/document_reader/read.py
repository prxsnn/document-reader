"""From scores per word to fields, line items and how sure we are of each."""

from dataclasses import dataclass, field

import numpy as np

from .fields import HEADER, same
from .small import FIELDS


@dataclass
class Value:
    text: str
    sure: float  # between 0 and 1
    page: int = 0
    box: tuple = ()
    others: list = field(default_factory=list)  # (text, sure) of the other candidates
    place: int = 0  # where it starts in the document's text
    agreed: bool = True  # False when a second reader read something else


@dataclass
class Item:
    values: dict  # field -> Value
    page: int = 0

    @property
    def sure(self):
        """A line is right only when every part is, so it is as sure as its weakest part."""
        return min(v.sure for v in self.values.values())


@dataclass
class Reading:
    header: dict  # field -> Value; the text is "" when the document has no such field
    items: list
    known: bool = True  # is it a form like those the reader was trained on?
    limits: dict | None = None  # measured for the readers that took part in this reading
    readers: str = "the layout model"  # who read it, in words for a person


def join(words):
    text = " ".join(words)
    for mark in ",.;:)-/":
        text = text.replace(f" {mark}", mark)
    for mark in "($-/#":
        text = text.replace(f"{mark} ", mark)
    return text


def spans_of(page, tags):
    """Runs of words with the same field: (field, word numbers, how sure)."""
    names = np.concatenate([tags[:, :1], tags[:, 1::2] + tags[:, 2::2]], axis=1)
    runs, last = [], {}  # last: field -> its latest run
    for i, name in enumerate(names.argmax(1)):
        if not name:
            continue
        begins = tags[i, 2 * name - 1] > tags[i, 2 * name]
        # An address goes on in the next line, with words of other columns in between.
        if name in last and not begins and _near(page.boxes[last[name][-1]], page.boxes[i]):
            last[name].append(i)
        else:
            last[name] = [i]
            runs.append((name, last[name]))
    return [(FIELDS[n - 1], w, _sure(page, names[:, n], w)) for n, w in runs]


def _near(above, below):
    """Is the word on the same line or the next one?"""
    height = max(above[3] - above[1], below[3] - below[1])
    return (below[1] + below[3] - above[1] - above[3]) / 2 < 2.2 * height


def _sure(page, chance, words):
    """All words must belong to the field, and the words next to them must not."""
    beside = [i for i in (words[0] - 1, words[-1] + 1) if 0 <= i < len(chance)]
    beside = [i for i in beside if page.rows[i] in (page.rows[words[0]], page.rows[words[-1]])]
    return float(chance[words].min() * (1 - max(chance[beside], default=0.0)))


def value_of(page, words, sure):
    boxes = page.boxes[words]
    box = (*boxes[:, :2].min(0).tolist(), *boxes[:, 2:].max(0).tolist())
    place = min((page.spans[w][0] for w in words), default=0) if page.spans else 0
    return Value(join([page.words[w] for w in words]), sure, page.number, box, place=place)


def choose(name, found, absent):
    """One header field, from all the places where it was seen.

    The same text in several places adds up; different texts compete.
    """
    groups = []
    for value in found:
        group = next((g for g in groups if same(name, g[0].text, value.text)), None)
        if group:
            group.append(value)
        else:
            groups.append([value])
    if not groups:
        return Value("", absent)
    scores = [1 - float(np.prod([1 - v.sure for v in g])) for g in groups]
    order = np.argsort(scores)[::-1]
    top = max(groups[order[0]], key=lambda v: v.sure)
    top.others = [(groups[i][0].text, scores[i]) for i in order[1:]]
    top.sure = scores[order[0]] * float(np.prod([1 - scores[i] for i in order[1:]]))
    return top


def read(pages, scores):
    """Turn the small reader's scores for all pages of one document into a Reading."""
    found, items = {name: [] for name in HEADER}, []
    absent = dict.fromkeys(HEADER, 1.0)
    for page, (tags, starts) in zip(pages, scores, strict=True):
        for k, name in enumerate(HEADER):
            if len(tags):
                most = float((tags[:, 1 + 2 * k] + tags[:, 2 + 2 * k]).max())
                absent[name] = min(absent[name], 1 - most)
        current = None
        for name, words, sure in spans_of(page, tags):
            value = value_of(page, words, sure)
            if name in HEADER:
                found[name].append(value)
                continue
            if current is None or name in current.values or starts[words[0]] > 0.5:
                current = Item({}, page.number)
                items.append(current)
            current.values[name] = value
    return Reading({n: choose(n, found[n], absent[n]) for n in HEADER}, items)

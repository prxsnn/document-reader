"""Would simple templates do it? The baseline without any learning.

    python scripts/11_pdf_words.py read models/small-pdf <train|valid|test|new>   (first)
    python scripts/17_simple_baseline.py models/small-pdf

For each document, take the most similar training documents. Where did their fields stand, and which
printed words stood before them ("Order #")? Read the same places here, and let them vote. This is
how classic invoice software works, except that a person draws its templates.

The settings were chosen on the validation documents. Then the second question: is the trained layout
model needed, or would templates do as the first of the two readers? Both pairs are compared by the same
rule: the texts are equal and the value is possible. No limit on sureness, because templates have none.
"""

import json
import pickle
import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from document_reader.data import load, split
from document_reader.fields import GROUP, HEADER, KIND, plausible
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.pdf_labels import scanner_missed
from document_reader.read import Reading, Value
from document_reader.score import counts, right_header, summary
from document_reader.together import combine

folder = Path(sys.argv[1])
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
found = {
    part: pickle.loads(Path(f"results/pdf-words-{folder.name}-{part}.pkl").read_bytes())
    for part in ("train", "valid", "test", "new")
}


def shape(word):
    """'Order' and 'order:' are the same printed word, and 05/27/20 is like 06/30/20."""
    return re.sub(r"\d", "0", re.sub(r"[:;,.]+$", "", word.lower()))


def row_run(page, first, gap):
    """The words from `first` to the right, until a wide gap or the end of the row."""
    run = [first]
    for k in range(first + 1, len(page.words)):
        if page.rows[k] != page.rows[first] or page.boxes[k][0] - page.boxes[run[-1]][2] > gap:
            break
        run.append(k)
    return run


def template(document):
    """Every labelled header value: page, box, the words before it, and how many words it has."""
    places = []
    for field, item, spans in document.marks:
        if item is not None:
            continue
        for number, page in enumerate(document.pages):
            inside = [
                k
                for k, (a, b) in enumerate(page.spans)
                if any(a < end and b > at for at, end in spans)
            ]
            if not inside:
                continue
            boxes = page.boxes[inside]
            box = np.concatenate([boxes[:, :2].min(0), boxes[:, 2:].max(0)])
            before = [
                k
                for k in range(max(inside[0] - 2, 0), inside[0])
                if page.rows[k] == page.rows[inside[0]]
            ]
            places.append(
                {
                    "field": field, "page": number, "box": box, "words": len(inside),
                    "last": number == len(document.pages) - 1,
                    "rows": len(set(page.rows[inside])), "before": [shape(page.words[k]) for k in before],
                }
            )  # fmt: skip
    return places


SHAPES = {}


def shapes_of(page):
    if id(page) not in SHAPES:
        SHAPES[id(page)] = [shape(w) for w in page.words]
    return SHAPES[id(page)]


def by_words(page, place, gap):
    """After the same printed words as in the template, the nearest to where they stood."""
    before = place["before"]
    if not before:
        return []
    shapes = shapes_of(page)
    starts = [
        k + len(before)
        for k in range(len(shapes) - len(before))
        if shapes[k] == before[0]
        and shapes[k : k + len(before)] == before
        and page.rows[k] == page.rows[k + len(before)]
    ]
    if not starts:
        return []
    x, y = place["box"][:2]
    first = min(starts, key=lambda k: abs(page.boxes[k][0] - x) + abs(page.boxes[k][1] - y))
    return row_run(page, first, gap)


def by_place(page, place, near):
    """The words that stand where the value stood, a little wider to the right."""
    x0, y0, x1, y1 = place["box"]
    middle = (page.boxes[:, :2] + page.boxes[:, 2:]) / 2
    high = (y1 - y0) / place["rows"] * near
    ok = (middle[:, 0] > x0 - 0.01) & (middle[:, 0] < x1 + 0.04)
    return list(np.flatnonzero(ok & (middle[:, 1] > y0 - high) & (middle[:, 1] < y1 + high)))


def text_of(page, run, field):
    words = [page.words[k] for k in run]
    if KIND[field] in ("date", "price", "number"):  # one word, the first that can be right
        return next((w for w in words if any(c.isdigit() for c in w) and plausible(field, w)), "")
    return " ".join(words)


class Templates:
    def __init__(self, training):
        self.forms = KnownForms([form_words(d.pages[0]) for d in training])
        self.places = [template(d) for d in training]
        self.near = {}

    def nearest(self, document, count):
        if document.name in self.near:
            return self.near[document.name][:count]
        words = form_words(document.pages[0]) & self.forms.weight.keys()
        size = self.forms._size(words)
        near = [
            sum(self.forms.weight[w] ** 2 for w in words & other) / (size * other_size)
            for other, other_size in zip(self.forms.sets, self.forms.sizes, strict=True)
        ]
        self.near[document.name] = [(k, near[k]) for k in np.argsort(near)[::-1][:20]]
        return self.near[document.name][:count]

    def read(self, document, count, near, gap):
        votes = {field: Counter() for field in HEADER}
        for k, weight in self.nearest(document, count):
            seen = set()
            for place in self.places[k]:
                number = (
                    len(document.pages) - 1 if place["last"] and place["page"] else place["page"]
                )
                if number >= len(document.pages) or not document.pages[number].words:
                    continue
                page, field = document.pages[number], place["field"]
                for run in (by_words(page, place, gap), by_place(page, place, near)):
                    text = text_of(page, run, field)
                    if text:
                        votes[field][text] += weight
                        seen.add(field)
            for field in HEADER.keys() - {p["field"] for p in self.places[k]}:
                votes[field][""] += 2 * weight  # this form has no such field
        return {f: v.most_common(1)[0][0] if v else "" for f, v in votes.items()}


templates = Templates([d for d, _ in found["train"].values()])


def tables(part, which, **settings):
    """Right, found and labelled values of every document. Lines are left out."""
    rows = []
    for name, (document, _) in found[part].items():
        rows.append(counts(document, which(name, document, **settings), []))
        rows[-1][-1] = 0
    return np.array(rows)


def with_templates(name, document, **settings):
    return templates.read(document, **settings)


best = max(
    (dict(zip(("count", "near", "gap"), s, strict=True)) for s in product((1, 3, 5, 9), (0.3, 0.6), (0.015, 0.03))),
    key=lambda s: summary(tables("valid", with_templates, **s).sum(0))["header"],
)  # fmt: skip
print("chosen on the validation documents:", best)
result = {"settings": best}
rng = np.random.default_rng(0)
for part, title in (("valid", "documents that set the limits"), ("test", "known forms"), ("new", "new forms")):  # fmt: skip
    simple = tables(part, with_templates, **best)
    learned = np.array(
        [
            counts(d, {k: v.text for k, v in reading.header.items()}, [])
            for d, reading in found[part].values()
        ]
    )
    learned[:, -1] = 0
    draws = rng.integers(0, len(simple), (2000, len(simple)))
    gap = [
        summary(learned[k].sum(0))["header"] - summary(simple[k].sum(0))["header"] for k in draws
    ]
    each = summary(simple.sum(0))
    result[title] = {
        "documents": len(simple),
        "templates, header F1": round(each["header"], 4),
        "layout model, header F1": round(summary(learned.sum(0))["header"], 4),
        "layout model is better by": [round(float(g), 3) for g in np.percentile(gap, [2.5, 97.5])],
        "templates by field": {f: round(each[f], 3) for f in HEADER},
        "numbers right": round(
            float(np.mean([
                counts(d, templates.read(d, **best), [])[[list(HEADER).index(f) for f in HEADER if GROUP[f] == "numbers"], 0].mean()
                for d, _ in found[part].values()
            ])), 4,
        ),
    }  # fmt: skip
# Is the layout model needed?
pages = {}
for row in map(json.loads, Path("results/pages-after.jsonl").open()):
    pages.setdefault(row["document"], {})[row["page"]] = row


def agreement(part, first):
    """What passes when the first reader and the vision model write the same."""
    total, ok, wrong = 0, 0, 0
    for name, (document, small) in found[part].items():
        rows = sorted(pages[name].items())
        seen = join_pages([read_page(r["text"], r["pieces"], k) for k, r in rows])
        service = combine(small, seen, document.pages).header
        both = combine(first(document, small), seen, document.pages).header
        for field, value in both.items():
            if scanner_missed(document, field, service[field]):
                continue  # no label, for either pair
            total += 1
            if value.agreed and plausible(field, value.text):
                ok += 1
                wrong += not right_header(document, field, value.text)
    return {"pass": round(ok / total, 4), "wrong": wrong, "of": ok}


def from_templates(document, _):
    return Reading({f: Value(t, 0.5) for f, t in templates.read(document, **best).items()}, [])


result["passes when both write the same"] = {
    f"{title}, {who} and vision model": agreement(part, first)
    for part, title in (("test", "known forms"), ("new", "new forms, no guard"))
    for who, first in (("templates", from_templates), ("layout model", lambda _, small: small))
}
Path("results/simple_baseline.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))

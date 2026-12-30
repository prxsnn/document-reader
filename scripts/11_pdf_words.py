"""The benchmark's words come from a scanner. The service takes them from the PDF itself.

    python scripts/11_pdf_words.py read <model folder> <valid|test|new>   (can run side by side)
    python scripts/11_pdf_words.py compare <model folder>
    python scripts/11_pdf_words.py vision <model folder>    the vision model alone, same documents
    python scripts/11_pdf_words.py both <model folder>      both readers, with their own limits

`forms2` at the end takes the second choice of forms (scripts/01) and pages-after-2.jsonl. Any other name at
the end, such as `after-4b`, takes the pages of another vision model, and leaves the service's limits alone.

A promise holds only for the kind of input it was measured on. So `compare` sets the guard and
the limits again on words from the PDF, and writes them to the model folder for the service.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from document_reader.approve import cases, choose_limit, outcome
from document_reader.data import load, split
from document_reader.fields import GROUP
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.pdf import pages_of
from document_reader.pdf_labels import on_pdf_words, scanner_missed
from document_reader.read import read
from document_reader.score import f1
from document_reader.small import SmallReader
from document_reader.together import combine

kind = sys.argv.pop() if sys.argv[-1] == "forms2" else "forms"
step, folder = sys.argv[1], Path(sys.argv[2])
other = sys.argv[3] if step in ("vision", "both") and len(sys.argv) > 3 else ""
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", kind)
pairs: dict = {}  # what both readers say together, by document
SEEN = Path(f"results/pages-{other or ('after' if kind == 'forms' else 'after-2')}.jsonl")


def kept(part):
    return Path(f"results/pdf-words-{folder.name}-{part}.pkl")


def read_part(part):
    reader, found = SmallReader(folder), {}
    for n in names[part]:
        document = on_pdf_words(documents[n])
        if document:  # the others are pictures and need the vision model
            found[n] = document, read(document.pages, reader.scores(document.pages))
    kept(part).write_bytes(pickle.dumps(found))


def score(readings, truth):
    texts = {}
    for n, reading in readings.items():
        lines = [{k: v.text for k, v in i.values.items()} for i in reading.items]
        texts[n] = {k: v.text for k, v in reading.header.items()}, lines
    result = f1([truth[n] for n in texts], texts)
    return {k: round(result[k], 4) for k in ("header", "line_item", "micro")}


def unjudged(document, reading, field):
    """Can the labels not judge this value? Where they cannot judge the pair, they judge no reader.

    The vision model alone names no place on the page. So a missing label would count as its mistake, and
    not as one of the pair. That made it look worse than it is until I noticed.
    """
    reading = pairs.get(document.name, reading)
    return scanner_missed(document, field, reading.header[field])


def judged(document, reading):
    """The decisions that the labels can judge."""
    return [
        c
        for c in cases(document, reading)
        if c.field == "line_item" or not unjudged(document, reading, c.field)
    ]


def passing(found, forms, limits):
    every = [
        (forms.knows(document.pages[0]), c)
        for document, reading in found.values()
        for c in judged(document, reading)
    ]
    rows = {}
    for group, limit in limits.items():
        of_group = [(known, c) for known, c in every if GROUP[c.field] == group]
        for guard in (False, True):
            inside = [c for known, c in of_group if known or not guard]
            row = outcome(inside, limit)
            row["approved"] *= len(inside) / len(of_group)
            title = f"{group}, {'guard' if guard else 'no guard'}"
            rows[title] = {k: round(v, 4) for k, v in row.items()}
    return rows


def with_vision(parts, alone):
    """The same documents, read by the vision model too, joined as the service joins them."""
    pages = {}
    for row in map(json.loads, SEEN.open()):
        pages.setdefault(row["document"], {})[row["page"]] = row
    joined = {}
    for part, found in parts.items():
        joined[part] = {}
        for n, (document, small) in found.items():
            if len(pages.get(n, ())) < len(document.pages):
                continue  # another vision model may have read fewer documents
            rows = sorted(pages[n].items())
            seen = join_pages([read_page(r["text"], r["pieces"], k) for k, r in rows])
            if small:
                pairs[n] = combine(small, seen, document.pages)
            joined[part][n] = document, seen if alone else pairs[n]
    return joined


def pictures(part, found):
    """Documents without text in the PDF. Only the vision model can read them."""
    if step != "vision":
        return None
    blank = {n: (documents[n], None) for n in names[part] if n not in found}
    seen = {n: reading for n, (_, reading) in with_vision({part: blank}, True)[part].items()}
    return {"documents": len(seen), **score(seen, documents)} if seen else None


def compare():
    parts = {p: pickle.loads(kept(p).read_bytes()) for p in ("valid", "test", "new")}
    if step != "compare":
        parts = with_vision(parts, step == "vision")
    training = []
    for n in names["train"]:
        page = pages_of(documents[n].path)[0]
        training.append(form_words(page if page.words else documents[n].pages[0]))
    forms = KnownForms(training)
    near = [forms.likeness(document.pages[0]) for document, _ in parts["valid"].values()]
    forms.least = float(np.quantile(near, 0.05))
    result = {"least": forms.least}
    for allowed in (0.01, 0.02, 0.05):
        limits = {}
        for group in ("numbers", "texts", "lines"):
            seen = [
                c
                for document, reading in parts["valid"].values()
                if forms.knows(document.pages[0])
                for c in judged(document, reading)
                if GROUP[c.field] == group
            ]
            limits[group] = choose_limit([c.sure for c in seen], [c.right for c in seen], allowed)
        result[f"{allowed:.0%} allowed"] = {"limits": limits}
        for part, found in parts.items():
            result[f"{allowed:.0%} allowed"][part] = passing(found, forms, limits)
    name = "_".join(
        [folder.name, *([step] if step != "compare" else []), *([other] if other else [])]
    )
    path = Path(f"results/pdf_words_{name}.json")
    before = json.loads(path.read_text()) if path.exists() else {}
    for part, found in parts.items():
        scanned = Path(f"results/small-move-forms-200-0-{part}.pkl")
        if scanned.exists() and kind == "forms":
            scanner = pickle.loads(scanned.read_bytes())
            with_scanner = score({n: scanner[n] for n in found}, documents)
        else:  # these readings of script 03 are large and not kept; their score does not change
            with_scanner = before.get(part, {}).get("words from the scanner")
        truth = {n: document for n, (document, _) in found.items()}
        result[part] = {
            "documents": len(names[part]),
            "with text in the PDF": len(found),
            "known": sum(forms.knows(document.pages[0]) for document in truth.values()),
            "words from the scanner": with_scanner,
            "words from the PDF": score({n: reading for n, (_, reading) in found.items()}, truth),
            "pictures": pictures(part, found),
            "not judged": sum(
                unjudged(document, reading, field)
                for document, reading in found.values()
                for field in reading.header
            ),
        }
    limits = json.dumps(result["1% allowed"]["limits"])
    if step == "compare":
        forms.save(folder / "forms.json")
        (folder / "limits.json").write_text(limits)
    elif step == "both" and not other:  # another reader needs other limits
        (folder / "limits-with-vision.json").write_text(limits)
    path.write_text(json.dumps(result, indent=1))
    for part in parts:
        print(part, result[part])
        for allowed in ("1% allowed", "2% allowed", "5% allowed"):
            for title, row in result[allowed][part].items():
                if row["approved"]:
                    print(f"   {allowed}, {title}: {row['approved']:.1%} pass,", end=" ")
                    print(f"{row['error']:.2%} wrong ({row['wrong']})")


read_part(sys.argv[3]) if step == "read" else compare()

"""Every reader on the same documents: how often it is right, and what may pass without a person.

    python scripts/07_compare.py

Uses whatever is in results/: small-forms-200-0-*.pkl and pages-<name>.jsonl. Writes results/compare.json.
"""

import json
import pickle
from pathlib import Path

import numpy as np

from document_reader.approve import cases, choose_limit, outcome
from document_reader.data import load, split
from document_reader.fields import GROUP
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.score import counts, summary
from document_reader.together import combine

PARTS = ("valid", "test", "new")
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
forms = KnownForms([form_words(documents[n].pages[0]) for n in names["train"]])
near = [forms.likeness(documents[n].pages[0]) for n in names["valid"]]
forms.least = float(np.quantile(near, 0.05))  # lets in 95% of the known forms


def small_readings(name, part):
    path = Path(f"results/{name}-forms-200-0-{part}.pkl")
    return pickle.loads(path.read_bytes()) if path.exists() else {}


def vision_readings(name):
    """Whole documents only: a document with a missing page is left out."""
    pages = {}
    for line in Path(f"results/pages-{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        pages.setdefault(row["document"], {})[row["page"]] = row
    return {
        name: join_pages([read_page(p["text"], p["pieces"], n) for n, p in sorted(found.items())])
        for name, found in pages.items()
        if len(found) == len(documents[name].pages)
    }


def plain(reading):
    lines = [{k: v.text for k, v in i.values.items()} for i in reading.items]
    return {k: v.text for k, v in reading.header.items()}, lines


def chance_range(tables, name, times=2000):
    """How far the F1 would move with other documents of the same kind."""
    rng, scores = np.random.default_rng(0), []
    for _ in range(times):
        some = tables[rng.integers(0, len(tables), len(tables))].sum(0)
        scores.append(summary(some)[name])
    return [round(float(x), 3) for x in np.percentile(scores, [2.5, 97.5])]


def passing(found, limits):
    """Per group: what passes at these limits, among all cases, with and without the guard."""
    rows = {}
    for group, limit in limits.items():
        every = [(known, c) for known, c in found if GROUP[c.field] == group]
        for guard in (False, True):
            inside = [c for known, c in every if known or not guard]
            row = outcome(inside, limit)
            row["approved"] *= len(inside) / len(every)
            rows[f"{group}, {'guard' if guard else 'no guard'}"] = {
                k: round(v, 4) for k, v in row.items()
            }
    return rows


def report(readings):
    result, decisions = {}, {}
    for part in PARTS:
        wanted = [documents[n] for n in names[part] if n in readings]
        if not wanted:
            continue
        tables = np.array([counts(d, *plain(readings[d.name])) for d in wanted])
        decisions[part] = [
            (forms.knows(d.pages[0]), c) for d in wanted for c in cases(d, readings[d.name])
        ]
        result[part] = {
            "documents": len(wanted),
            "f1": {k: round(v, 4) for k, v in summary(tables.sum(0)).items()},
            "header range": chance_range(tables, "header"),
            "line range": chance_range(tables, "line_item"),
        }
    for allowed in (0.01, 0.02, 0.05, 0.1) if "valid" in decisions else ():
        limits = {}
        for group in ("numbers", "texts", "lines"):
            seen = [c for known, c in decisions["valid"] if known and GROUP[c.field] == group]
            limits[group] = choose_limit([c.sure for c in seen], [c.right for c in seen], allowed)
        for part, found in decisions.items():
            result[part][f"{allowed:.0%} allowed"] = {"limits": limits, **passing(found, limits)}
    return result


readers = {}
for name, title in (("small", "small"), ("small-move", "small, moved pages")):
    found = {n: r for part in PARTS for n, r in small_readings(name, part).items()}
    if found:
        readers[title] = small = found
for path in sorted(Path("results").glob("pages-*.jsonl")):
    name = path.stem.removeprefix("pages-")
    if name.endswith("-2"):  # the second choice of forms, for script 11
        continue
    readers[f"vision, {name}"] = vision_readings(name)
if readers.keys() >= {"small", "vision, after"}:
    vision = readers["vision, after"]
    readers["both"] = {
        n: combine(small[n], vision[n], documents[n].pages) for n in small.keys() & vision.keys()
    }
if readers.keys() >= {"vision, before", "vision, after"}:  # on the same documents
    first = readers["vision, before"]
    readers["vision, after, same"] = {n: readers["vision, after"][n] for n in first}
table = {}
for name, readings in readers.items():
    table[name] = report(readings)
    for part, row in table[name].items():
        print(f"{name:16} {part:6} {row['documents']:4} header {row['f1']['header']:.3f}", end=" ")
        print(f"lines {row['f1']['line_item']:.3f} all {row['f1']['micro']:.3f}")
        for key in [k for k in row if "allowed" in k]:
            for group, r in row[key].items():
                if group != "limits" and r["approved"]:
                    print(f"    {key}, {group}: {r['approved']:.1%} pass, {r['error']:.2%} wrong")
Path("results/compare.json").write_text(json.dumps(table, indent=1))

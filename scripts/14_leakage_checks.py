"""Can the results be trusted? What test documents share with the others, and how much of the result is luck.

    python scripts/11_pdf_words.py read models/small-pdf <train|valid|test|new>   (first, about 1 minute each)
    python scripts/14_leakage_checks.py models/small-pdf

1. What do test documents share with training documents: contract numbers, names, almost the same pages?
2. Do the readers know values by heart? Names that stood in training against names that never did.
3. The result without documents that share something, and without the rule that was written after a look at the test.
4. Values of one document are not independent, so the intervals count documents.
5. The 1% promise again on 1,000 other ways to divide the documents that no model was trained on.
6. Forms that differ a little from a known one.
7. A mistake on purpose: limits chosen on training documents.
"""

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from document_reader import approve
from document_reader.approve import choose_limit, sums_agree, upper_bound
from document_reader.data import load, split
from document_reader.fields import GROUP, HEADER
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.pdf import pages_of
from document_reader.pdf_labels import scanner_missed
from document_reader.score import right_header
from document_reader.together import combine

folder = Path(sys.argv[1])
# The three passed test values that differ from the labels. On the page all three are right: two dates have no
# label, and one label stops in the middle of an address (looked up by hand, see docs/EVALUATION.md).
LABEL_WRONG = {
    ("81697b3f", "flight_from"),
    ("81697b3f", "flight_to"),
    ("fefc1fe0", "tv_address"),
}
ALIKE = 0.6  # share of word 4-grams in common from which two documents count as almost the same
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
out: dict = {}


def squeezed(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


def values(name: str, field: str) -> set[str]:
    return {squeezed(t) for t in documents[name].header.get(field, []) if squeezed(t)}


def kept(part: str) -> dict:
    path = Path(f"results/pdf-words-{folder.name}-{part}.pkl")
    return pickle.loads(path.read_bytes()) if path.exists() else {}


def shared_words(rows: list[str], others: list[str]) -> np.ndarray:
    """For each document the largest share of word 4-grams in common with one of the others."""
    texts = [" ".join(w for p in documents[n].pages for w in p.words) for n in rows + others]
    grams = CountVectorizer(token_pattern=r"\S+", ngram_range=(4, 4), binary=True)
    table = grams.fit_transform(texts).astype(np.float32)
    size = np.asarray(table.sum(1)).ravel()
    both = (table[: len(rows)] @ table[len(rows) :].T).toarray()
    return (both / (size[: len(rows), None] + size[None, len(rows) :] - both + 1e-9)).max(1)


# The decisions: one row for each header value that the labels can judge.
def decisions(found: dict, vision: dict | None, forms: KnownForms) -> list[dict]:
    rows = []
    for name, (document, small) in found.items():
        reading = combine(small, vision[name], document.pages) if vision else small
        known, sums = forms.knows(document.pages[0]), sums_agree(reading)
        for field in HEADER:
            value = reading.header[field]
            if scanner_missed(document, field, value):
                continue
            rows.append(
                {
                    "document": name, "field": field, "group": GROUP[field], "known": known,
                    # The other fixed rules: both readers agree, and the lines add up to the total.
                    "sure": value.sure if value.agreed and (field != "gross_amount" or sums is not False) else 0.0,
                    "possible": approve.plausible(field, value.text),
                    "right": right_header(document, field, value.text),
                }
            )  # fmt: skip
    return rows


def limits_from(rows: list[dict], rule: bool = True) -> dict:
    limits = {}
    for group in ("numbers", "texts"):
        seen = [r for r in rows if r["known"] and r["group"] == group]
        sure = [r["sure"] if r["possible"] or not rule else 0.0 for r in seen]
        limits[group] = choose_limit(sure, [r["right"] for r in seen])
    return limits


def passes(row: dict, limits: dict, rule: bool = True) -> bool:
    limit = limits[row["group"]]
    return (
        row["known"]
        and limit is not None
        and row["sure"] >= limit
        and (row["possible"] or not rule)
    )


def result(rows: list[dict], limits: dict, rule: bool = True, draws: int = 5000) -> dict:
    """What passes, how much of it is wrong, and how both would move with other documents."""
    table = {}
    for row in rows:
        line = table.setdefault(row["document"], [0, 0, 0])
        ok = passes(row, limits, rule)
        line[0] += 1
        line[1] += ok
        line[2] += ok and not row["right"]
    each = np.array(list(table.values()), dtype=float)
    total = each.sum(0)
    some = each[np.random.default_rng(0).integers(0, len(each), (draws, len(each)))].sum(1)
    share, wrong = some[:, 1] / some[:, 0], some[:, 2] / np.maximum(some[:, 1], 1)
    return {
        "documents": len(each), "values": int(total[0]), "passed": int(total[1]), "wrong": int(total[2]),
        "share": round(total[1] / total[0], 4), "share range": np.percentile(share, [2.5, 97.5]).round(4).tolist(),
        "error": round(total[2] / max(total[1], 1), 4),
        "error range, documents drawn again": np.percentile(wrong, [2.5, 97.5]).round(4).tolist(),
        "error at most, if values were independent": round(upper_bound(int(total[2]), int(total[1])), 4),
        "documents with a wrong value that passed": int((each[:, 2] > 0).sum()),
        "such documents at most": round(upper_bound(int((each[:, 2] > 0).sum()), len(each)), 4),
    }  # fmt: skip


def show(title: str, row: dict) -> dict:
    print(f"{title:66s} {row['share']:.1%} pass, {row['wrong']} of {row['passed']} wrong, "
          f"{row['documents']} documents", flush=True)  # fmt: skip
    return row


# 1. Overlap
overlap = {}
for part in ("test", "new"):
    for field in HEADER:
        seen = set().union(*(values(n, field) for n in names["train"]))
        have = [n for n in names[part] if values(n, field)]
        overlap[f"{part}, {field}"] = [sum(bool(values(n, field) & seen) for n in have), len(have)]
    near = shared_words(names[part], names["train"])
    overlap[f"{part}, almost the same text as a training document"] = [
        int((near >= ALIKE).sum()),
        len(near),
    ]
out["documents whose value also stands in a training document"] = overlap
print(json.dumps(overlap, indent=1))

parts = {p: kept(p) for p in ("train", "valid", "test", "new")}
training = []
for n in names["train"]:
    page = pages_of(documents[n].path)[0]
    training.append(form_words(page if page.words else documents[n].pages[0]))
forms = KnownForms(training)
near = [forms.likeness(document.pages[0]) for document, _ in parts["valid"].values()]
forms.least = float(np.quantile(near, 0.05))
seen_pages: dict = {}
for row in map(json.loads, Path("results/pages-after.jsonl").open()):
    seen_pages.setdefault(row["document"], {})[row["page"]] = row
vision = {
    n: join_pages([read_page(p["text"], p["pieces"], k) for k, p in sorted(pages.items())])
    for n, pages in seen_pages.items()
}
both = {p: decisions(parts[p], vision, forms) for p in ("valid", "test", "new")}
one = {p: decisions(parts[p], None, forms) for p in parts if parts[p]}

# 2 and 3. The result as published, and without what could flatter it
limits = limits_from(both["valid"])
test = both["test"]
out["as published"] = show("known forms, both readers", result(test, limits))
used = names["train"] + names["valid"]
contracts = set().union(*(values(n, "contract_num") for n in used))
close = dict(zip(names["test"], shared_words(names["test"], used), strict=True))
apart = [
    r for r in test
    if not values(r["document"], "contract_num") & contracts and close[r["document"]] < ALIKE
]  # fmt: skip
out["without documents that share a contract or most of their text"] = show(
    "without shared contracts and almost equal documents", result(apart, limits)
)
known_values = {f: set().union(*(values(n, f) for n in names["train"])) for f in HEADER}
texts = [r for r in test if r["group"] == "texts" and values(r["document"], r["field"])]
for title, wanted in (("stood in training", True), ("never stood in training", False)):
    rows = [
        r
        for r in texts
        if bool(values(r["document"], r["field"]) & known_values[r["field"]]) == wanted
    ]
    row = show(f"names and addresses that {title}", result(rows, limits))
    row["read right"] = round(float(np.mean([r["right"] for r in rows])), 4)
    print(f"{'':66s} {row['read right']:.1%} read right")
    out[f"names and addresses that {title}"] = row
blind = limits_from(both["valid"], rule=False)
out["without the rule for missing and impossible values"] = show(
    "without the rule that was written after a look at the test", result(test, blind, rule=False)
)

# 5. The limits again on every document of a known form that no model was trained on, and other divisions
pool = both["valid"] + test
for group in ("numbers", "texts"):
    of_group = [r for r in pool if r["group"] == group]
    row = result(of_group, limits)
    out[f"the same limits on all documents that no model was trained on, {group}"] = show(
        f"all, {group}", row
    )
by_document: dict = {}
for row in pool:
    by_document.setdefault(row["document"], []).append(row)
held, size = sorted(by_document), len({r["document"] for r in both["valid"]})
mended = {
    n: [{**r, "right": r["right"] or (n[:8], r["field"]) in LABEL_WRONG} for r in its]
    for n, its in by_document.items()
}
divisions = {}
runs = [(count, by_document, "") for count in (size, 130, 160, 200)]
for count, by_document, note in [*runs, (size, mended, ", three wrong labels corrected")]:
    rng, shares, passed, wrong = np.random.default_rng(1), [], 0, 0
    proved = {"numbers": 0, "texts": 0}
    for _ in range(1000):
        order = rng.permutation(len(held))
        first = [r for i in order[:count] for r in by_document[held[i]]]
        rest = [r for i in order[count:] for r in by_document[held[i]]]
        its = limits_from(first)
        ok = [r for r in rest if passes(r, its)]
        shares.append(len(ok) / len(rest))
        passed, wrong = passed + len(ok), wrong + sum(not r["right"] for r in ok)
        for group in proved:
            proved[group] += its[group] is not None
    low, middle, high = np.percentile(shares, [2.5, 50, 97.5]).round(4).tolist()
    divisions[f"{count}{note}"] = {
        "share that passes": round(float(np.mean(shares)), 4), "middle": middle, "range": [low, high],
        "wrong among them": round(wrong / passed, 4),
        "divisions in which a limit could be proved": {g: n / 1000 for g, n in proved.items()},
    }  # fmt: skip
    print(count, "documents for the limits" + note, divisions[f"{count}{note}"], flush=True)
out["1,000 other divisions, by the number of documents that set the limits"] = divisions

# 6. Forms that differ a little: errors by the likeness to the nearest training form, without the guard
like = {
    n: forms.likeness(document.pages[0])
    for p in ("test", "new")
    for n, (document, _) in parts[p].items()
}
edges = {}
for low, high in ((0, 0.3), (0.3, forms.least), (forms.least, 0.65), (0.65, 1.01)):
    rows = [{**r, "known": True} for r in test + both["new"] if low <= like[r["document"]] < high]
    edges[f"{low:.2f} to {min(high, 1):.2f}"] = show(
        f"likeness {low:.2f} to {high:.2f}", result(rows, limits)
    )
out["by likeness to the nearest known form, without the guard"] = edges

# 7. Limits from documents that the reader was trained on, for the layout model alone
if "train" in one:
    for title, source in (("other documents", "valid"), ("its own training documents", "train")):
        its = limits_from(one[source])
        out[f"layout model alone, limits from {title}"] = show(
            f"layout model alone, limits from {title}", result(one["test"], its)
        ) | {"limits": its}
Path("results/leakage_checks.json").write_text(json.dumps(out, indent=1))

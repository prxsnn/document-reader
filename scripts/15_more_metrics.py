"""Other metrics for the same test documents. Added afterwards: the main metrics were fixed before.

    python scripts/11_pdf_words.py read models/small-pdf <train|valid|test|new>   (first, about 1 minute each)
    python scripts/15_more_metrics.py models/small-pdf

1. Calibration: when the reader is 95% sure, is it right 95 times in 100?
2. Coverage against risk: how many errors come through when more or fewer values pass?
3. Which values are wrong although the reader is over 90% sure, and does a stricter rule for blanks help?
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from document_reader import approve
from document_reader.approve import choose_limit
from document_reader.data import load, split
from document_reader.fields import GROUP, HEADER
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.pdf import pages_of
from document_reader.pdf_labels import scanner_missed
from document_reader.score import right_header
from document_reader.together import combine, same_value

folder = Path(sys.argv[1])
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
training = []
for n in names["train"]:
    page = pages_of(documents[n].path)[0]
    training.append(form_words(page if page.words else documents[n].pages[0]))
forms = KnownForms(training)
found = {
    p: pickle.loads(Path(f"results/pdf-words-{folder.name}-{p}.pkl").read_bytes())
    for p in ("valid", "test", "new")
}
forms.least = float(
    np.quantile([forms.likeness(d.pages[0]) for d, _ in found["valid"].values()], 0.05)
)
seen: dict = {}
for row in map(json.loads, Path("results/pages-after.jsonl").open()):
    seen.setdefault(row["document"], {})[row["page"]] = row


def table(part: str) -> dict[str, np.ndarray]:
    """One entry per header value that the labels can judge: how sure, right or not, numbers or text."""
    rows = []
    for name, (document, small) in found[part].items():
        pages = [
            read_page(p["text"], p["pieces"], k) for k, p in sorted(seen.get(name, {}).items())
        ]
        reading = join_pages(pages)
        both = combine(small, reading, document.pages)
        known = forms.knows(document.pages[0])
        for field in HEADER:
            value = both.header[field]
            if not scanner_missed(document, field, value):
                sure = value.sure if approve.plausible(field, value.text) else 0.0
                stopped = bool(approve.blocked(both, field))
                agree = same_value(field, small.header[field].text, reading.header[field].text)
                right = right_header(document, field, value.text)
                blank = not value.text
                less = min(small.header[field].sure, reading.header[field].sure) if sure else 0.0
                rows.append(
                    (name, sure, right, GROUP[field], known, field, blank, agree, stopped, less)
                )
    keys = (
        "document",
        "sure",
        "right",
        "group",
        "known",
        "field",
        "blank",
        "agree",
        "stopped",
        "less",
    )
    return {k: np.array(c) for k, c in zip(keys, zip(*rows, strict=True), strict=True)}


def calibration(sure: np.ndarray, right: np.ndarray, bins: int = 10) -> dict:
    """The expected calibration error, with bins of the same width and with bins of the same size."""
    wide = np.minimum((sure * bins).astype(int), bins - 1)
    full = np.empty(len(sure), int)
    full[np.argsort(sure, kind="stable")] = np.arange(len(sure)) * bins // len(sure)
    error = {}
    for name, which in (("same width", wide), ("same size", full)):
        gap = [(which == b).sum() * abs(sure[which == b].mean() - right[which == b].mean())
               for b in np.unique(which)]  # fmt: skip
        error[name] = round(float(sum(gap)) / len(sure), 4)
    lines = [
        {"values": int((wide == b).sum()), "sure": round(float(sure[wide == b].mean()), 3),
         "right": round(float(right[wide == b].mean()), 3)}
        for b in np.unique(wide)
    ]  # fmt: skip
    return {"calibration error": error, "by how sure": lines}


def coverage(sure: np.ndarray, right: np.ndarray) -> dict:
    """The surest values first. Equal scores in the order of the documents, so a few points can move a little."""
    wrong = np.cumsum(~right[np.argsort(-sure, kind="stable")])
    count = np.arange(1, len(sure) + 1)
    best = np.cumsum(np.sort(~right)) / count
    points = {}
    for share in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        k = round(share * len(sure))
        points[f"{share:.0%} pass"] = {
            "wrong": int(wrong[k - 1]),
            "of": k,
            "share": round(wrong[k - 1] / k, 4),
        }
    return {
        "points": points, "area under the curve": round(float((wrong / count).mean()), 4),
        "area of a perfect order": round(float(best.mean()), 4),
        "area without any order": round(float((~right).mean()), 4),
        "chance that a right value is surer than a wrong one (ROC-AUC)": round(roc_auc_score(right, sure), 4),
    }  # fmt: skip


out = {}
rows = {p: table(p) for p in ("valid", "test", "new")}
limits = {}
for r in rows.values():
    r["passing"] = np.where(
        r["stopped"], 0.0, r["sure"]
    )  # a value that a fixed rule stops never passes
for group in ("numbers", "texts"):
    v = rows["valid"]
    keep = v["known"] & (v["group"] == group)
    limits[group] = choose_limit(v["passing"][keep].tolist(), v["right"][keep].tolist())
out["limits, from the validation documents"] = limits
for part, title in (("test", "known forms"), ("new", "new forms")):
    r = rows[part]
    out[title] = {"values": len(r["sure"]), "right": round(float(r["right"].mean()), 4)}
    out[title] |= calibration(r["sure"], r["right"]) | coverage(r["sure"], r["right"])
    ok = r["passing"] >= np.array([limits[g] for g in r["group"]])
    out[title]["with the limits in use, known or not"] = {
        "pass": round(float(ok.mean()), 4), "wrong": int((ok & ~r["right"]).sum()), "of": int(ok.sum())
    }  # fmt: skip
t = rows["test"]
ok = t["known"] & (t["passing"] >= np.array([limits[g] for g in t["group"]]))
out["check, as published"] = [
    round(float(ok.mean()), 4),
    int((ok & ~t["right"]).sum()),
    int(ok.sum()),
]


def limits_of(sure: dict) -> dict:
    v, chosen = rows["valid"], {}
    for group in ("numbers", "texts"):
        keep = v["known"] & (v["group"] == group)
        chosen[group] = choose_limit(
            np.where(v["stopped"], 0.0, sure["valid"])[keep].tolist(), v["right"][keep].tolist()
        )
    return chosen


# Every ad order names a TV station, so a blank there is a miss of the reader, not a fact about the page.
now = {p: r["sure"] for p, r in rows.items()}
station = {
    p: np.where(r["blank"] & (r["field"] == "property"), 0.0, r["sure"]) for p, r in rows.items()
}
blanks = {p: np.where(r["blank"] & r["agree"], r["less"], r["sure"]) for p, r in rows.items()}
always = {p: np.where(r["agree"], r["less"], r["sure"]) for p, r in rows.items()}
for title, sure in (
    ("as it is", now),
    ("a blank TV station goes to a person", station),
    ("every shared blank gets the lower sureness", blanks),
    ("every agreement gets the lower sureness", always),
):
    its, line = limits_of(sure), {}
    for part, name in (("test", "known forms"), ("new", "new forms")):
        r, s = rows[part], sure[part]
        ok = np.where(r["stopped"], 0.0, s) >= np.array([its[g] for g in r["group"]])
        ok &= r["known"] | (part == "new")
        false = (s > 0.9) & ~r["right"]
        line[name] = {
            "over 90% sure": int((s > 0.9).sum()),
            "wrong among them": int(false.sum()),
            "of these, both readers found nothing": int((false & r["blank"] & r["agree"]).sum()),
            "pass": round(float(ok.mean()), 4),
            "wrong that pass": int((ok & ~r["right"]).sum()),
            "calibration error": calibration(s, r["right"])["calibration error"]["same width"],
            "ROC-AUC": round(roc_auc_score(r["right"], s), 4),
        }
    out[f"rule for blanks: {title}"] = line
Path("results/more_metrics.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

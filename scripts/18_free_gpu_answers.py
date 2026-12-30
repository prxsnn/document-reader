"""What the free GPU run answered: one larger model against the pair, and a second training of the pair.

    python scripts/18_free_gpu_answers.py      (after notebooks/open_questions_on_a_free_gpu.ipynb and scripts/11)

1. One larger model alone. It gets its own limits from the same documents. What may pass at 1%?
2. The same number of values, the surest ones of each reader: how many are wrong?
3. The second training, with other forms kept away. Can the pair keep the promise there too? If not, why?
4. Both again on 1,000 other ways to divide the documents, and with the labels corrected that a look at the
   page showed to be wrong.

The rule from before the run: the result in the README stays the pair on the first choice of forms.
"""

import hashlib
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from document_reader import approve
from document_reader.approve import cases, choose_limit
from document_reader.data import load, split
from document_reader.fields import GROUP
from document_reader.layout import KnownForms, form_words
from document_reader.page_text import join_pages, read_page
from document_reader.pdf import pages_of
from document_reader.pdf_labels import scanner_missed
from document_reader.together import combine, printed

approve.upper_bound = lru_cache(maxsize=None)(
    approve.upper_bound
)  # the same few counts, many times

# Labels that are missing or cut, each looked up on its page after the first result was known. The second part is
# a fingerprint of what the page says, so that only this reading counts as right. Left out on purpose: a station
# with its city in front, an agency with a code behind it, and every blank that should not be one.
LABEL_WRONG = {
    ("81697b3f", "flight_from"): "f747a912",
    ("81697b3f", "flight_to"): "45dd5b49",
    ("4add49ba", "contract_num"): "133117e2",
    ("23332425", "flight_from"): "73a86709",
    ("23332425", "flight_to"): "acb4ccc9",
    ("f7635eed", "flight_from"): "18e4fff7",
    ("f7635eed", "flight_to"): "1f1a7549",
    ("d02b547f", "tv_address"): "53d72ddd",
    ("b47d90c5", "tv_address"): "53d72ddd",
    ("fefc1fe0", "tv_address"): "6c1a48df",
    ("0617c152", "product"): "5129e52e",
    ("68652dd0", "product"): "2962edd3",
    ("ef640e66", "product"): "f3f78546",
}
# The label is the station alone. The page also prints it with its city. Counted as wrong, except in one test.
ARGUABLE = {("61b76c06", "property"): "b3c1f330"}
SETS, KNOWN = "documents that set the limits", "known forms"
NEEDED = 299  # values without one mistake that prove "at most 1%"
documents = load("data/ad-buy-form")


def seen_by(name: str) -> dict:
    pages: dict = {}
    for row in map(json.loads, Path(f"results/pages-{name}.jsonl").open()):
        pages.setdefault(row["document"], {})[row["page"]] = row
    return {
        n: join_pages([read_page(p["text"], p["pieces"], k) for k, p in sorted(its.items())])
        for n, its in pages.items()
        if len(its) == len(documents[n].pages)
    }


def checked(reading, pages):
    """The cheapest second witness: the value must be among the words of the PDF, or a person looks."""
    reading = deepcopy(reading)
    for value in reading.header.values():
        if value.text and not printed(value, pages):
            value.agreed = False
    return reading


def fingerprint(text: str) -> str:
    return hashlib.sha1(re.sub(r"[^0-9a-z]", "", text.lower()).encode()).hexdigest()[:8]


def rows_of(kind: str, folder: str, pages: str) -> dict:
    """Every header value that the labels can judge, as each reader alone and as the pair read it."""
    names, vision, table = split("data/ad-buy-form", kind), seen_by(pages), {}
    training = []
    for n in names["train"]:
        page = pages_of(documents[n].path)[0]
        training.append(form_words(page if page.words else documents[n].pages[0]))
    forms, near = KnownForms(training), None
    for part, title in (("valid", SETS), ("test", KNOWN)):
        found = pickle.loads(Path(f"results/pdf-words-{folder}-{part}.pkl").read_bytes())
        if near is None:
            near = [forms.likeness(document.pages[0]) for document, _ in found.values()]
            forms.least = float(np.quantile(near, 0.05))
        for n, (document, small) in found.items():
            pair, known = combine(small, vision[n], document.pages), forms.knows(document.pages[0])
            readings = {
                "layout model": small,
                "vision model": vision[n],
                "vision model, value must be in the PDF's text": checked(vision[n], document.pages),
                "the pair": pair,
            }
            for who, reading in readings.items():
                for c in cases(document, reading):
                    # Where the labels cannot judge the pair, they judge nobody. Otherwise a reader that names
                    # no place on the page would get mistakes for missing labels, and the pair would not.
                    if c.field == "line_item" or scanner_missed(
                        document, c.field, pair.header[c.field]
                    ):
                        continue
                    table.setdefault(who, {SETS: [], KNOWN: []})[title].append(
                        {"document": n, "field": c.field, "group": GROUP[c.field], "known": known, "right": c.right,
                         "sure": c.sure, "before the rules": reading.header[c.field].sure, "print": fingerprint(c.text)}
                    )  # fmt: skip
    return table


def corrected(parts: dict, labels: dict = LABEL_WRONG) -> dict:
    return {
        title: [
            {**r, "right": r["right"] or labels.get((r["document"][:8], r["field"])) == r["print"]}
            for r in rows
        ]
        for title, rows in parts.items()
    }


def limits_from(rows: list[dict], allowed: float = 0.01) -> dict:
    limits = {}
    for g in ("numbers", "texts"):
        seen = [r for r in rows if r["group"] == g and r["known"]]
        limits[g] = choose_limit([r["sure"] for r in seen], [r["right"] for r in seen], allowed)
    return limits


def passing(rows: list[dict], limits: dict) -> dict:
    ok = [
        r for r in rows
        if r["known"] and limits[r["group"]] is not None and r["sure"] >= limits[r["group"]]
    ]  # fmt: skip
    wrong = sum(not r["right"] for r in ok)
    return {
        "values": len(rows), "pass": len(ok), "share": round(len(ok) / len(rows), 4), "wrong": wrong,
        "wrong at most": round(approve.upper_bound(wrong, len(ok)), 4) if ok else None,
    }  # fmt: skip


def promise(parts: dict) -> dict:
    table = {}
    for allowed in (0.01, 0.02, 0.05):
        limits = limits_from(parts[SETS], allowed)
        table[f"{allowed:.0%} allowed"] = {"limits": limits, **passing(parts[KNOWN], limits)}
    return table


def surest(rows: list[dict], count: int) -> int:
    return sum(not r["right"] for r in sorted(rows, key=lambda r: -r["before the rules"])[:count])


def proof(rows: list[dict]) -> dict:
    """Could 1% be proved at all? A value that a rule stops never passes, so it does not count here."""
    table = {}
    for g in ("numbers", "texts"):
        order = sorted(
            (r for r in rows if r["group"] == g and r["known"] and r["sure"] > 0),
            key=lambda r: -r["sure"],
        )
        wrong = [(k + 1, r) for k, r in enumerate(order) if not r["right"]]
        table[g] = {
            "values that may pass": len(order),
            "needed without a mistake": NEEDED,
            "mistakes among the surest 299": [
                [k, r["document"][:8], r["field"]] for k, r in wrong if k <= NEEDED
            ],
            "next mistake at place": next((k for k, _ in wrong if k > NEEDED), None),
        }
    return table


def divisions(job: tuple) -> dict:
    """The documents of known forms that no model was trained on, divided in other ways."""
    parts, count = job
    by: dict = {}
    for r in parts[SETS] + parts[KNOWN]:
        if r["known"]:
            by.setdefault(r["document"], []).append(r)
    held, rng, shares, proved = sorted(by), np.random.default_rng(1), [], {"numbers": 0, "texts": 0}
    passed = wrong = 0
    for _ in range(1000):
        order = rng.permutation(len(held))
        limits = limits_from([r for i in order[:count] for r in by[held[i]]])
        row = passing([r for i in order[count:] for r in by[held[i]]], limits)
        shares.append(row["share"])
        passed, wrong = passed + row["pass"], wrong + row["wrong"]
        for g in proved:
            proved[g] += limits[g] is not None
    return {
        "a limit could be proved": {g: n / 1000 for g, n in proved.items()},
        "share that passes, of known forms": round(float(np.mean(shares)), 4),
        "range": np.percentile(shares, [2.5, 97.5]).round(4).tolist(),
        "wrong among them": round(wrong / passed, 4) if passed else None,
    }


if __name__ == "__main__":
    runs = {
        "first choice of forms, vision model with 2 billion weights": ("forms", "small-pdf", "after"),
        "first choice of forms, vision model with 4 billion weights": ("forms", "small-pdf", "after-4b"),
        "second choice of forms, both trained again": ("forms2", "small-pdf2", "after-2"),
    }  # fmt: skip
    out: dict = {}
    with ProcessPoolExecutor(4) as pool:
        tables = dict(zip(runs, pool.map(rows_of, *zip(*runs.values(), strict=True)), strict=True))
        jobs = {}
        for title, table in tables.items():
            for who, parts in table.items():
                size = len({r["document"] for r in parts[SETS] if r["known"]})
                sizes = (size, 130, 150) if who == "the pair" and "second" in title else (size,)
                for note, its in (("", parts), (", labels corrected", corrected(parts))):
                    for n in sizes:
                        jobs[title, who, f"{n} documents set the limits{note}"] = (its, n)
        others = dict(zip(jobs, pool.map(divisions, jobs.values(), chunksize=1), strict=True))
    for title, table in tables.items():
        result = promise(table["the pair"])["1% allowed"]
        count = 989 if "first" in title else round(989 / 1196 * result["values"])
        out[title] = {
            who: {
                "promise": promise(parts),
                "promise, labels corrected": promise(corrected(parts)),
                f"wrong among its {count} surest values": surest(parts[KNOWN], count),
                "the same, labels corrected": surest(corrected(parts)[KNOWN], count),
                "can 1% be proved": proof(parts[SETS]),
                "1,000 other divisions": {
                    k[2]: v for k, v in others.items() if k[:2] == (title, who)
                },
            }
            for who, parts in table.items()
        }
        for who, parts in table.items():
            out[title][who]["promise, if the one arguable station name counts as right"] = promise(
                corrected(parts, ARGUABLE)
            )["1% allowed"]
    Path("results/free_gpu_answers.json").write_text(json.dumps(out, indent=1))
    for title, table in out.items():
        print("\n" + title)
        for who, row in table.items():
            print("  " + who)
            for name in ("promise", "promise, labels corrected"):
                for allowed, r in row[name].items():
                    print(
                        f"    {name}, {allowed}: {r['share']:.1%} pass, {r['wrong']} of {r['pass']} wrong"
                    )
            r = row["promise, if the one arguable station name counts as right"]
            print(
                f"    if the station name counts as right, 1%: {r['share']:.1%} pass, {r['wrong']} of {r['pass']} wrong"
            )
            print(
                "   ",
                {
                    k: v
                    for k, v in row.items()
                    if k.startswith("wrong among") or k == "the same, labels corrected"
                },
            )
            print("   ", row["can 1% be proved"])
            for name, r in row["1,000 other divisions"].items():
                print("   ", name, r)

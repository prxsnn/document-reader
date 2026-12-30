"""The questions a sceptical interviewer asks first, answered from the saved readings.

    python scripts/11_pdf_words.py read models/small-pdf <valid|test|new>   (first, about 1 minute each)
    python scripts/11_pdf_words.py both models/small-pdf                    (sets the limits)
    python scripts/16_hard_questions.py models/small-pdf

1. What does each part of the rule add? Is "both agree" enough without any sureness?
2. Which fields pass, and does the money pass?
3. Do blanks ("this document has no agency") make the result look better? And the joined dates?
4. How many documents need nobody at all?
5. Line amounts: does "they add up to the total" prove them, also on new forms?
6. Values that the labels cannot judge: what if all of them were wrong?
7. How many different forms are there, and is the result on new forms only about one of them?
8. The model before training: could it not read, or did it only write in another format?
   And, once notebooks/open_questions_on_a_free_gpu.ipynb has run: would examples or size do it too?
9. How long until the random checks notice a broken promise?
10. Is the pair better than one reader alone, when the same number of values pass?
11. The readers differ. Could the surer one decide?
12. What did the training teach: to read, or to know the forms by heart?
13. How often is the PDF's own text wrong, although the page is right?
"""

import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from document_reader.approve import (
    amounts_proved,
    decide,
    line_amounts,
    lower_bound,
    sums_agree,
    upper_bound,
)
from document_reader.data import load, split
from document_reader.fields import GROUP, HEADER, KIND, amount, plausible
from document_reader.layout import KnownForms
from document_reader.page_text import join_pages, read_page
from document_reader.pdf_labels import scanner_missed
from document_reader.read import Item, Value
from document_reader.score import counts, f1, item_fields_f1, right_header, summary
from document_reader.together import combine

folder = Path(sys.argv[1])
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
forms = KnownForms.load(folder / "forms.json")
limits = json.loads((folder / "limits-with-vision.json").read_text())
form = json.loads(Path("results/forms.json").read_text())["form"]
PARTS = {"valid": "documents that set the limits", "test": "known forms", "new": "new forms"}
out: dict = {}


def pages_by(name: str) -> dict:
    """What the vision model wrote, by document and page."""
    found: dict = defaultdict(dict)
    for row in map(json.loads, Path(f"results/pages-{name}.jsonl").open()):
        found[row["document"]][row["page"]] = row
    return found


def reading(pages: dict):
    return join_pages([read_page(p["text"], p["pieces"], k) for k, p in sorted(pages.items())])


after, readings = pages_by("after"), {}
first = {}
for part in PARTS:
    found = pickle.loads(Path(f"results/pdf-words-{folder.name}-{part}.pkl").read_bytes())
    for name, (document, small) in found.items():
        both = combine(small, reading(after[name]), document.pages)
        first[name] = small
        both.known, both.limits = forms.knows(document.pages[0]), limits
        readings[name] = part, document, both

# One row for each header value, with the service's own decision.
rows = {p: [] for p in PARTS}
for name, (part, document, both) in readings.items():
    decided = {f: why for line, f, _, _, why in decide(both, limits) if line is None}
    for field in HEADER:
        value = both.header[field]
        rows[part].append(
            {
                "document": name, "field": field, "known": both.known, "sure": value.sure, "why": decided[field],
                "possible": plausible(field, value.text), "agreed": value.agreed, "blank": not value.text,
                "adds up": field != "gross_amount" or sums_agree(both) is not False,
                "sure enough": value.sure >= limits[GROUP[field]],
                "right": right_header(document, field, value.text),
                "judged": not scanner_missed(document, field, value),
            }
        )  # fmt: skip


def share(part: str, passes) -> dict:
    seen = [r for r in rows[part] if r["judged"]]
    ok = [r for r in seen if passes(r)]
    wrong = sum(not r["right"] for r in ok)
    return {"pass": round(len(ok) / len(seen), 4), "wrong": wrong, "of": len(ok)}


# 1. What each part of the rule adds
STEPS = {
    "everything passes": (),
    "both readers agree": ("agreed",),
    "+ possible value": ("agreed", "possible"),
    "+ known form": ("agreed", "possible", "known"),
    "+ sure enough": ("agreed", "possible", "known", "sure enough"),
    "+ total fits the lines (the service)": ("agreed", "possible", "known", "sure enough", "adds up"),
    "the service without the agreement rule": ("possible", "known", "sure enough", "adds up"),
}  # fmt: skip
out["what each part of the rule adds"] = {
    step: {title: share(p, lambda r, needs=needs: all(r[n] for n in needs)) for p, title in PARTS.items()}
    for step, needs in STEPS.items()
}  # fmt: skip
for part in PARTS:  # the table must describe what the service really does
    last = out["what each part of the rule adds"]["+ total fits the lines (the service)"]
    assert last[PARTS[part]]["of"] == share(part, lambda r: not r["why"])["of"]

# 2. and 3. By field, and without blanks
test = [r for r in rows["test"] if r["judged"]]
out["by field, known forms"] = {
    field: {
        "values": sum(r["field"] == field for r in test),
        "pass": sum(r["field"] == field and not r["why"] for r in test),
        "of these blank": sum(r["field"] == field and not r["why"] and r["blank"] for r in test),
        "differ from the label": sum(
            r["field"] == field and not r["why"] and not r["right"] for r in test
        ),
    }
    for field in HEADER
}
totals = [
    r for p in ("valid", "test") for r in rows[p]
    if r["judged"] and not r["why"] and r["field"] == "gross_amount"
]  # fmt: skip
out["the total alone, all documents of known forms"] = {
    "pass": len(totals), "wrong": sum(not r["right"] for r in totals), "really wrong at most": round(upper_bound(0, len(totals)), 4)
}  # fmt: skip
printed = [r for r in test if not r["blank"]]
out["without blanks, known forms"] = {
    "values": len(printed),
    "pass": round(sum(not r["why"] for r in printed) / len(printed), 4),
}
published, differ = load("data/ad-buy-form", repair=False), Counter()
for r in test:
    if not r["why"]:
        name, text = r["document"], readings[r["document"]][2].header[r["field"]].text
        if not right_header(published[name], r["field"], text):
            differ["differ from the label"] += 1
            differ["of these, the label is a date cut in half"] += r["right"]
out["labels exactly as published, dates not joined, known forms"] = dict(differ)
out["why values wait, known forms"] = dict(Counter(r["why"] or "passes" for r in test))


# 4. and 5. Whole documents, and line amounts
def amounts(part: str) -> dict:
    count: Counter = Counter()
    for own, document, both in readings.values():
        if own != part:
            continue
        found, labelled = (
            line_amounts(both),
            [amount(i.get("sub_amount", "")) for i in document.items],
        )
        header = [why for line, *_, why in decide(both, limits) if line is None]
        numbers = [
            why for line, f, _, _, why in decide(both, limits)
            if line is None and GROUP[f] == "numbers"
        ]  # fmt: skip
        # On a new form the service passes nothing. There this shows what the rule would do.
        proved = amounts_proved(both) and (both.known or part == "new")
        count["documents"] += 1
        count["every header value passes"] += not any(header)
        count["contract number, dates and total pass"] += not any(numbers)
        count["the same, and all line amounts are proved"] += not any(numbers) and proved
        count["nothing left for a person"] += not any(why for *_, why in decide(both, limits))
        count["documents with amounts in the lines"] += bool(found)
        count["line amounts read"] += len(found)
        if proved:
            count["documents whose amounts add up"] += 1
            count["line amounts in them"] += len(found)
            count["of these not in the labels"] += sum(
                (Counter(found) - Counter(labelled)).values()
            )
            count["total right there"] += right_header(
                document, "gross_amount", both.header["gross_amount"].text
            )
            total = amount((document.header.get("gross_amount") or [""])[0])
            count["labels add up there too"] += (
                total is not None and abs(sum(a or 0 for a in labelled) - total) < 0.02 * len(labelled)
            )  # fmt: skip
    return dict(count)


out["whole documents and line amounts"] = {title: amounts(p) for p, title in PARTS.items()}
for part, title in PARTS.items():
    bad = {r["document"] for r in rows[part] if r["judged"] and not r["right"]}
    out["whole documents and line amounts"][title]["all header values read right"] = sum(
        own == part for own, *_ in readings.values()
    ) - len(bad)

# 6. Values that the labels cannot judge
left_out = [r for r in rows["test"] if not r["judged"]]
now = share("test", lambda r: not r["why"])
extra = sum(not r["why"] for r in left_out)
out["left out because the label is missing, known forms"] = {
    "values": len(left_out),
    "of these pass": extra,
    "worst case, all of them wrong": round((now["wrong"] + extra) / (now["of"] + extra), 4),
}


# 7. Forms
def header_f1(which: list[str], texts: dict) -> float:
    return round(f1([documents[n] for n in which], texts)["header"], 4)


vision_texts = {n: ({k: v.text for k, v in reading(after[n]).header.items()}, []) for n in after}
kinds = {p: Counter(form[n] for n in names[p]) for p in ("train", *PARTS)}
largest = [f for f, _ in kinds["new"].most_common(2)]
rest = [n for n in names["new"] if form[n] not in largest and n in readings]
out["forms"] = {
    "different forms": {p: len(c) for p, c in kinds.items()},
    "documents of the largest": {p: [n for _, n in c.most_common(4)] for p, c in kinds.items()},
    "vision model, header F1 on new forms": {
        **{
            f"form {f}": [
                header_f1([n for n in names["new"] if form[n] == f and n in readings], vision_texts),
                sum(form[n] == f and n in readings for n in names["new"]),
            ]
            for f in largest
        },
        "all other forms": [header_f1(rest, vision_texts), len(rest)],
        "their number": len({form[n] for n in rest}),
        "mean over forms, each form counts once": round(
            float(
                np.mean(
                    [
                        header_f1([n for n in names["new"] if form[n] == f and n in readings], vision_texts)
                        for f in {form[n] for n in names["new"] if n in readings}
                    ]
                )
            ), 4,
        ),
    },
}  # fmt: skip

# 8. The published model: the same text, read with more patience
DATE, MONEY = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}"), re.compile(r"\$?\s?\d[\d,]*\.\d\d")


def patient(pages: dict):
    """Takes dates and amounts from any row after 'lines:', and one date out of a range."""
    result = []
    for k, page in sorted(pages.items()):
        header, _ = read_page(page["text"], page["pieces"], k)
        for name, value in header.items():
            dates = DATE.findall(value.text)
            if KIND[name] == "date" and dates:
                value.text = dates[0] if name == "flight_from" else dates[-1]
        items, inside = [], False
        for row in page["text"].split("\n"):
            if row.strip().lower().startswith("lines:"):
                inside = True
                continue
            dates, money = DATE.findall(row), MONEY.findall(row)
            if not inside or not (dates or money) or row.strip().lower().startswith("total"):
                continue
            cells, texts = [c.strip() for c in row.split("|")], {}
            if len(cells) > 2:
                texts |= {"channel": cells[0], "program_desc": cells[1]}
            if dates:
                texts |= {"program_start_date": dates[0], "program_end_date": dates[-1]}
            if money:
                texts["sub_amount"] = money[-1]
            items.append(Item({n: Value(t, 0.5, k) for n, t in texts.items()}, k))
        result.append((header, items))
    return join_pages(result)


def plain(found) -> tuple:
    lines = [{k: v.text for k, v in i.values.items()} for i in found.items]
    return {k: v.text for k, v in found.header.items()}, lines


MODELS = {
    "as published": "before",
    "as published, two examples shown": "small",
    "8 billion weights, two examples shown": "large",
    "fine-tuned": "after",
}
seen = {t: pages_by(n) for t, n in MODELS.items() if Path(f"results/pages-{n}.jsonl").exists()}


def ability(seen: dict) -> dict:
    """The models in `seen` on the documents that all of them have read completely."""
    rng, compared = np.random.default_rng(0), {}
    for part in ("test", "new"):
        whole = [
            {n for n, p in s.items() if len(p) == len(documents[n].pages)} for s in seen.values()
        ]
        same = [n for n in names[part] if all(n in w for w in whole)]
        wanted = [documents[n] for n in same]
        draws, tuned = rng.integers(0, len(same), (2000, len(same))), None
        for title, pages in reversed(seen.items()):
            for how, take in (("strict", reading), ("patient", patient)):
                texts = {n: plain(take(pages[n])) for n in same}
                score, inside = f1(wanted, texts), item_fields_f1(wanted, texts)
                row = compared[f"{PARTS[part]}, {title}, {how}"] = {
                    "documents": len(same), "header": round(score["header"], 4), "whole lines": round(score["line_item"], 4),
                    "line amounts": round(inside["sub_amount"], 4), "line start dates": round(inside["program_start_date"], 4),
                }  # fmt: skip
                if how == "patient":
                    tables = np.array([counts(d, *texts[d.name]) for d in wanted])
                    drawn = np.array([summary(tables[k].sum(0))["header"] for k in draws])
                    tuned = drawn if title == "fine-tuned" else tuned
                    if title != "fine-tuned":
                        gap = np.percentile(tuned - drawn, [2.5, 97.5])
                        row["header, how far behind the fine-tuned one"] = [
                            round(float(g), 3) for g in gap
                        ]
    return compared


out["the model before training: format or ability?"] = ability(
    {t: seen[t] for t in ("as published", "fine-tuned")}
)
if len(seen) > 2:  # fewer documents, since the run on the free GPU stopped before the longest pages
    out["would examples in the question do it too?"] = ability(seen)

# 9. The random checks: how many documents until a broken promise shows?
passed = sum(not r["why"] for r in test) / sum(own == "test" for own, *_ in readings.values())
rng, notice = np.random.default_rng(0), {}
for real in (0.02, 0.05, 0.1):
    needed = []
    for _ in range(1000):
        wrong = np.cumsum(rng.random(4000) < real)
        steps = np.arange(20, 4000, 20)
        needed.append(
            next((n for n in steps if lower_bound(int(wrong[n - 1]), int(n)) > 0.01), 4000)
        )
    notice[f"{real:.0%} really wrong"] = {
        "checks, middle of 1,000 runs": int(np.median(needed)),
        "documents": int(round(np.median(needed) / (0.02 * passed), -2)),
    }
clean = next(n for n in range(1, 2000) if upper_bound(0, n) <= 0.01)
out["random checks"] = {
    "values that pass per document": round(passed, 1),
    "clean checks that prove the promise": clean,
    "documents for that": int(round(clean / (0.02 * passed), -2)),
    "to notice that more than 1% are wrong": notice,
}


# 10. and 11. The pair against one reader
def alone(part: str) -> tuple[dict, dict]:
    surest: dict = {"layout model": [], "vision model": []}
    differ: Counter = Counter()
    for r in rows[part]:
        if not r["judged"]:
            continue
        document, name, field = readings[r["document"]][1], r["document"], r["field"]
        two = first[name].header[field], reading(after[name]).header[field]
        right = [right_header(document, field, v.text) for v in two]
        for title, value, ok in zip(surest, two, right, strict=True):
            surest[title].append((value.sure, ok))
        if not r["agreed"]:
            differ["values"] += 1
            differ["layout model right"] += right[0]
            differ["vision model right"] += right[1]
            differ["the surer one right"] += right[0] if two[0].sure >= two[1].sure else right[1]
            differ["neither right"] += not any(right)
    count = share("test", lambda r: not r["why"])["of"]
    wrong = {
        title: sum(not ok for _, ok in sorted(values, key=lambda v: -v[0])[:count])
        for title, values in surest.items()
    }
    return {"values": count, "wrong": wrong}, dict(differ)


same_number, _ = alone("test")
same_number["wrong"]["both, as in the service"] = share("test", lambda r: not r["why"])["wrong"]
out["the same number of values, the surest ones of each reader, known forms"] = same_number
out["where the readers differ"] = {PARTS[p]: alone(p)[1] for p in ("test", "new")}


# 12. What the training taught
def known_texts(field: str) -> set:
    texts = (t for n in names["train"] for t in documents[n].header.get(field, []))
    return {" ".join(t.lower().split()) for t in texts}


taught: dict = {}
in_training = {f: known_texts(f) for f in HEADER if GROUP[f] == "texts"}
for part in ("test", "new"):
    same = [
        n for n in names[part] if len(seen["as published"].get(n, ())) == len(documents[n].pages)
    ]
    row = taught[PARTS[part]] = {"documents": len(same)}
    each = {}
    for title in ("as published", "fine-tuned"):
        kinds_of, unseen = Counter(), Counter()
        each[title] = []
        for n in same:
            document, header = documents[n], reading(seen[title][n]).header
            texts = {f: v.text for f, v in header.items()}
            each[title].append(f1([document], {n: (texts, [])})["header"])
            for field, text in texts.items():
                wanted, ok = document.header.get(field), right_header(document, field, text)
                kinds_of[
                    "right" if ok else "invented, not on the page" if not wanted
                    else "other text" if text else "missed"
                ] += 1  # fmt: skip
                if wanted and field in in_training:
                    if not any(" ".join(t.lower().split()) in in_training[field] for t in wanted):
                        unseen["of"] += 1
                        unseen["right"] += ok
        row[title] = {**kinds_of, "names and addresses that never stood in training": dict(unseen)}
    gains = [b - a for a, b in zip(*each.values(), strict=True)]
    row["documents read better, worse"] = [sum(g > 0 for g in gains), sum(g < 0 for g in gains)]
out["what the training taught"] = taught


# 13. A scanned page can carry a text layer that somebody's program read wrongly
def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


learned = pickle.loads(Path(f"results/pdf-words-{folder.name}-train.pkl").read_bytes())
printed_numbers: Counter = Counter()
for document in [d for _, d, _ in readings.values()] + [d for d, _ in learned.values()]:
    if wanted := document.header.get("contract_num"):
        inside = " ".join(digits(w) for page in document.pages for w in page.words)
        printed_numbers["documents with a contract number"] += 1
        printed_numbers["not like that in the PDF's own text"] += not any(
            digits(text) in inside for text in wanted
        )
out["contract numbers in the PDF's own text"] = dict(printed_numbers)

Path("results/hard_questions.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

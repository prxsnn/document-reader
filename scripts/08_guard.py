"""Does the reader notice a form it has never seen? Also writes the files that the service needs.

    python scripts/08_guard.py <reader in results/compare.json> <model folder> [errors allowed]

The new forms were chosen by the same kind of likeness, so noticing them is partly by design.
The registration forms of the same benchmark are an independent check: nothing in them was
used to make the split.
"""

import json
import sys
from pathlib import Path

import numpy as np

from document_reader.data import load, split
from document_reader.layout import KnownForms, form_words

reader, folder = sys.argv[1], Path(sys.argv[2])
allowed = sys.argv[3] if len(sys.argv) > 3 else "1%"
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
forms = KnownForms([form_words(documents[n].pages[0]) for n in names["train"]])
near = {
    part: np.array([forms.likeness(documents[n].pages[0]) for n in names[part]])
    for part in ("valid", "test", "new")
}
forms.least = float(np.quantile(near["valid"], 0.05))
if Path("data/registration-form").exists():
    other = load("data/registration-form", repair=False)
    near["registration"] = np.array([forms.likeness(d.pages[0]) for d in other.values()])
report = {
    part: {
        "documents": len(x),
        "let in": int((x >= forms.least).sum()),
        "likeness": [round(float(v), 3) for v in np.percentile(x, [5, 50, 95, 100])],
    }
    for part, x in near.items()
}
print(json.dumps(report, indent=1))
Path("results/guard.json").write_text(json.dumps({"least": forms.least, **report}, indent=1))
forms.save(folder / "forms.json")
limits = json.loads(Path("results/compare.json").read_text())[reader]["valid"]
(folder / "limits.json").write_text(json.dumps(limits[f"{allowed} allowed"]["limits"]))

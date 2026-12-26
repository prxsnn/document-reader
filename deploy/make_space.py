"""Collect the files for a Hugging Face Space in the folder space-upload.

python deploy/make_space.py
"""

import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "space-upload"
# The shared GPU of Hugging Face supports only some versions of PyTorch. 2.13.0 is the newest one on its list
# (https://huggingface.co/docs/hub/spaces-zerogpu, December 2026).
PINNED = {"torch": "torch==2.13.0", "torchvision": "torchvision==0.28.0"}
HEADER = """---
title: Document reader
emoji: 🧾
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
python_version: "3.12"
license: mit
short_description: Reads invoices and says which values a person must check
---

# Document reader

Reads invoices and contracts for TV advertising. A value passes without a person only when the reader is sure, the form is one it knows, and
the lines add up to the total. The example documents are made up.
"""


def main():
    if not (ROOT / "models" / "small" / "reader.pt").exists():
        sys.exit("models/small is missing. See docs/DATA.md")
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", "training.pt", "log.jsonl")
    for folder in ("src", "examples", "models/small", "models/vision"):
        if (ROOT / folder).exists():
            shutil.copytree(ROOT / folder, OUT / folder, ignore=ignore)
    shutil.copy(ROOT / "app.py", OUT)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    # The Space brings gradio and spaces itself.
    # The vision model may be added later, as the folder models/vision of the Space.
    needs = project["dependencies"] + project["optional-dependencies"]["vision"]
    needs = [PINNED.get(n.split(">")[0], n) for n in needs]
    (OUT / "requirements.txt").write_text("\n".join(needs) + "\n")
    (OUT / "README.md").write_text(HEADER, encoding="utf-8")
    print("Upload everything inside", OUT)


if __name__ == "__main__":
    main()

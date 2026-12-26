"""Let the vision model read the three made-up examples once, for visitors who get no GPU time.

    python scripts/13_saved_examples.py models/vision [base model]

Writes examples/<name>.json: per page the text it wrote, and how sure it was of each piece.
"""

import json
import sys
from pathlib import Path

import torch

from document_reader.vision import BASE, VisionReader, pictures

reader = VisionReader(sys.argv[2] if len(sys.argv) > 2 else BASE, sys.argv[1], dtype=torch.bfloat16)
for path in sorted(Path("examples").glob("*.pdf")):
    pages = reader.write(list(pictures(path)))
    path.with_suffix(".json").write_text(json.dumps(pages))
    print(path.name, len(pages), "pages", flush=True)

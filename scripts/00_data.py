"""Download the ad-buy forms of the VRDU benchmark, about 300 MB, into data/.

The benchmark's page names no licence, so its files are not part of this project.
"""

import subprocess
from pathlib import Path

SOURCE = "https://github.com/google-research-datasets/vrdu"
folder = Path("data")

if (folder / "ad-buy-form" / "main" / "dataset.jsonl.gz").exists():
    print("already here")
else:
    git = ["git", "-C", str(folder)]
    subprocess.run(
        ["git", "clone", "--depth=1", "--filter=blob:none", "--sparse", SOURCE, str(folder)],
        check=True,
    )
    subprocess.run([*git, "sparse-checkout", "set", "ad-buy-form"], check=True)
    for packed in (folder / "ad-buy-form" / "main").glob("*.tar.gz"):
        subprocess.run(["tar", "-xzf", str(packed), "-C", str(packed.parent)], check=True)
print("documents:", len(list((folder / "ad-buy-form" / "main" / "pdfs").glob("*.pdf"))))

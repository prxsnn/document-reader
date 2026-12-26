"""From a PDF to fields: the small reader, and the vision model when there is one."""

import json
import logging
from pathlib import Path

from .layout import KnownForms
from .pdf import pages_of
from .read import read
from .small import SmallReader
from .together import combine

log = logging.getLogger(__name__)


class Engine:
    def __init__(self, folder="models/small", vision=None):
        """`vision` is a VisionReader, or None on a computer without a GPU."""
        self.small, self.vision = SmallReader(folder), vision
        # Two readers together are surer than one, so each case has the limits measured for it.
        self.limits = _limits(folder, "limits.json")
        self.limits_with_vision = _limits(folder, "limits-with-vision.json")
        path = Path(folder) / "forms.json"
        self.forms = KnownForms.load(path) if path.exists() else None

    def __call__(self, path):
        pages = pages_of(path)
        found = read(pages, self.small.scores(pages))
        found.limits = self.limits
        if self.vision is not None:
            try:
                seen = self.vision.read(path)
                found = combine(found, seen, pages)
                found.limits = self.limits_with_vision
                found.readers = f"the layout model and {seen.readers}"
            except Exception as error:  # such as no GPU left: the small reader can work alone
                log.warning("no vision model", exc_info=error)
                found.readers = "the layout model only, because " + reason(error)
        found.known = bool(self.forms and pages and self.forms.knows(pages[0]))
        return found


def _limits(folder, name):
    path = Path(folder) / name
    return json.loads(path.read_text()) if path.exists() else {}


def reason(error):
    """The reason in words for a visitor. The log has the details."""
    if any(word in type(error).__name__ for word in ("Quota", "Duration", "Credits")):
        return (
            "the free GPU time for this visitor is used up. Signed in to Hugging Face, "
            "you get more, and the vision model can also read your own files"
        )
    if "Queue" in type(error).__name__:
        return "the shared GPU is busy. Try again in a minute to have the vision model read along"
    return f"the vision model failed ({type(error).__name__})"

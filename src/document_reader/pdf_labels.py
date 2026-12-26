"""The benchmark's labels, carried over to the words that the PDF itself contains.

The labels point at words that a scanner saw. The service reads the PDF's own words, which are
cut differently and are sometimes better ("US/Dem" instead of "US/D") and sometimes worse.
"""

from dataclasses import replace

import numpy as np

from .fields import HEADER, KIND
from .pdf import pages_of

NOWHERE = (-1, -1)  # the span of a word that the scanner did not see, or did not read right


def places(words, seen):
    """For every PDF word the scanner's word at the same place, or -1."""
    if not len(words) or not len(seen):
        return np.full(len(words), -1)
    a, b = words[:, None], seen[None]
    wide = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    high = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    shared = np.clip(wide, 0, None) * np.clip(high, 0, None)
    sizes = [np.prod(x[..., 2:] - x[..., :2], axis=-1) for x in (a, b)]
    share = shared / np.maximum(np.minimum(*sizes), 1e-9)
    return np.where(share.max(1) > 0.4, share.argmax(1), -1)


def on_pdf_words(document):
    """The same document with the PDF's words, or None when the PDF is a picture."""
    pages = pages_of(document.path)
    if len(pages) != len(document.pages) or not all(p.words for p in pages):
        return None
    labelled = [span for *_, spans in document.marks for span in spans]
    for page, scanned in zip(pages, document.pages, strict=True):
        page.spans = []
        for word, k in zip(page.words, places(page.boxes, scanned.boxes), strict=True):
            span = scanned.spans[k] if k >= 0 else NOWHERE
            if k >= 0 and scanned.words[k] != word:
                a, b = span
                if not any(a < end and b > at for at, end in labelled):
                    span = NOWHERE  # misread, so perhaps that is why it has no label
            page.spans.append(span)
    header = {name: list(texts) for name, texts in document.header.items()}
    items = [dict(item) for item in document.items]
    for name, item, spans in document.marks:
        if KIND[name] not in ("text", "address"):
            continue  # a wrong digit in the PDF's text stays wrong
        text = " ".join(
            word
            for page in pages
            for word, (a, b) in zip(page.words, page.spans, strict=True)
            if any(a < end and b > at for at, end in spans)
        )
        if text and item is None:
            header[name].append(text)
        elif text:
            items[item][name] = text
    return replace(document, pages=pages, header=header, items=items)


def scanner_missed(document, field, value):
    """The label is missing, and the scanner did not see the words that were read.

    Then the labels cannot say whether the reading is right.
    """
    if field not in HEADER or document.header.get(field) or not (value.text and value.box):
        return False
    page, (x0, y0, x1, y1) = document.pages[value.page], value.box
    middle = (page.boxes[:, :2] + page.boxes[:, 2:]) / 2
    inside = (middle > (x0, y0)).all(1) & (middle < (x1, y1)).all(1)
    return bool(inside.any()) and all(page.spans[i] == NOWHERE for i in np.flatnonzero(inside))

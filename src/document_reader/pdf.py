"""Words and their places from a PDF that has text in it."""

import re

import numpy as np
import pypdfium2 as pdfium

from .data import make_page, whole_dates

# The scanner makes "Cash/Trade" three words and leaves "06/07/20" whole. The reader learned from that.
WORD = re.compile(
    r"[^\W_]*\d(?:[\w.,/-]*\w)?|[^\W\d_]+(?:['.][^\W\d_]+)*(?:--+)?|--+|[^\s\ufffe\uffff]"
)


def turn_of(page, letters=None):
    """How far the page must be turned clockwise until its text is upright: 0, 90, 180 or 270.

    A page can say so itself, but some are printed sideways and do not. So the letters decide.
    """
    _, words, boxes = letters or _letters(page)
    ways = np.array(
        [
            boxes[k - 1, :2] - boxes[a, :2]
            for a, k in (w.span() for w in words)
            if k - a > 2  # the way from the first letter of a word to the last
        ]
    )
    if not len(ways):
        return page.get_rotation()
    x, y = ways.sum(0)
    if abs(x) >= abs(y):
        return 0 if x >= 0 else 180
    return 90 if y > 0 else 270


def _letters(page):
    text_page = page.get_textpage()
    text = text_page.get_text_range()
    boxes = [text_page.get_charbox(k, loose=True) for k in range(len(text))]
    return text, list(WORD.finditer(text)), np.array(boxes).reshape(-1, 4)


def upright(page, scale):
    """A picture of the page with its text upright. Boxes of values fit on this picture."""
    more = (turn_of(page) - page.get_rotation()) % 360
    return page.render(scale=scale, rotation=more).to_pil().convert("RGB")


def words_of(page):
    """Words of one page as the scanner's tokens look: text, box from 0 to 1, place in the text."""
    letters = _letters(page)
    text, words, places = letters
    left, bottom, right, top = page.get_bbox()
    turn, tokens = turn_of(page, letters), []
    for word in words:
        boxes = places[slice(*word.span())]
        x0, y0 = boxes[:, :2].min(0)
        x1, y1 = boxes[:, 2:].max(0)
        x0, x1 = (x0 - left) / (right - left), (x1 - left) / (right - left)
        y0, y1 = (top - y1) / (top - bottom), (top - y0) / (top - bottom)
        if turn == 90:
            x0, y0, x1, y1 = 1 - y1, x0, 1 - y0, x1
        elif turn == 180:
            x0, y0, x1, y1 = 1 - x1, 1 - y1, 1 - x0, 1 - y0
        elif turn == 270:
            x0, y0, x1, y1 = y0, 1 - x1, y1, 1 - x0
        box = [0, float(x0), float(y0), float(x1), float(y1)]
        tokens.append({"text": word.group(), "bbox": box, "segments": [list(word.span())]})
    return tokens, text


def pages_of(path):
    """The pages of a PDF, ready for the small reader. A scanned page has no words."""
    pdf, pages = pdfium.PdfDocument(path), []
    try:
        for number, page in enumerate(pdf):
            words = list(zip(*whole_dates(*words_of(page)), strict=True)) or [
                (),
                (),
                (),
            ]
            pages.append(make_page(number, *map(list, words)))
    finally:
        pdf.close()
    return pages

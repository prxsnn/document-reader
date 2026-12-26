"""What we read from an invoice, and when two readings count as the same."""

import re
from datetime import datetime

import editdistance

# field -> (kind, what it means, for the prompt and for the reviewer's screen)
HEADER = {
    "advertiser": ("text", "who the ad was bought for"),
    "agency": ("text", "the agency that placed the order"),
    "contract_num": ("number", "contract or order number"),
    "flight_from": ("date", "first day of the campaign"),
    "flight_to": ("date", "last day of the campaign"),
    "gross_amount": ("price", "total before the agency's commission"),
    "product": ("text", "the product or subject of the ad"),
    "tv_address": ("address", "address of the TV station"),
    "property": ("text", "the TV station"),
}
ITEM = {
    "channel": ("text", "channel of this line"),
    "program_desc": ("text", "program or time slot"),
    "program_start_date": ("date", "first day of this line"),
    "program_end_date": ("date", "last day of this line"),
    "sub_amount": ("price", "amount of this line"),
}
# Values that share a limit. A wrong date or amount costs money, a short company name seldom does.
GROUP = {
    name: "numbers"
    if name in ("contract_num", "flight_from", "flight_to", "gross_amount")
    else "texts"
    for name in HEADER
} | {"line_item": "lines"}
KIND = {name: kind for name, (kind, _) in {**HEADER, **ITEM}.items()}

_DATES = (
    "%m/%d/%y",
    "%m/%d/%Y",
    "%m/%d",
    "%b%d/%y",
    "%m-%d-%Y",
    "%m-%d-%y",
    "%B%d,%Y",
    "%Y/%m/%d",
)


def _date(text):
    text = re.sub(r"[^0-9a-zA-Z/\-,]", "", text)
    for pattern in _DATES:
        try:
            day = datetime.strptime(text, pattern)
            return day.year, frozenset((day.month, day.day))
        except ValueError:
            continue
    return None


def amount(text):
    """'$1,250.00' -> 1250.0, or None."""
    try:
        return float(re.sub(r"[^0-9.]", "", text))
    except ValueError:
        return None


def plausible(field, text):
    """Can this be right at all? '20/12/20' is no date here and '$5,950,00' is no amount.

    A missing contract number, date or total is not plausible either: a person looks for it.
    """
    text = "".join(text.split())
    if field not in GROUP or GROUP[field] != "numbers":
        return True
    if KIND[field] == "date":
        return _date(text) is not None
    if KIND[field] == "price":
        return re.fullmatch(r"\$?(\d{1,3}(,\d{3})+|\d+)(\.\d\d)?", text) is not None
    return any(c.isdigit() for c in text)


def same(field, a, b):
    """Do two texts say the same thing? These are the benchmark's own rules."""
    a, b, kind = " ".join(a.split()), " ".join(b.split()), KIND[field]
    if kind == "date":
        first, second = _date(a), _date(b)
        if first and second:
            return first == second
        kind = "text"
    if kind == "price":
        first, second = amount(a), amount(b)
        return first is not None and second is not None and abs(first - second) <= 0.01
    if kind == "address":
        return editdistance.eval(a, b) <= 3
    unwanted = r"[^0-9]" if kind == "number" else r"[^0-9a-zA-Z]"
    return re.sub(unwanted, "", a) == re.sub(unwanted, "", b)

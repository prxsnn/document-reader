"""Tests without a model or the dataset: small made-up pages."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest

from document_reader.approve import (
    amounts_proved,
    blocked,
    cases,
    choose_limit,
    decide,
    lower_bound,
    upper_bound,
)
from document_reader.data import Document, make_page, whole_dates, whole_label
from document_reader.desk import AlreadyAnswered, Desk
from document_reader.engine import Engine
from document_reader.fields import HEADER, ITEM, amount, plausible, same
from document_reader.layout import KnownForms, form_words
from document_reader.learn import moved
from document_reader.page_text import join_pages, read_page, write_page
from document_reader.page_text import reading_of as saved_reading
from document_reader.pdf import upright, words_of
from document_reader.read import Item, Reading, Value, choose, read
from document_reader.score import f1, match_items, right_header
from document_reader.small import FIELDS, TAGS, places_of, word_labels
from document_reader.together import combine, printed

EXAMPLE = Path(__file__).parents[1] / "examples" / "known-form.pdf"


@pytest.mark.parametrize(
    "field, a, b, expected",
    [
        ("flight_from", "10/13/20", "10/13/2020", True),
        ("flight_from", "10/13/20", "13 Oct 2020", False),
        (
            "flight_from",
            "01/02/20",
            "02/01/20",
            True,
        ),  # the benchmark allows both orders
        ("flight_from", "10/13/20", "10/14/20", False),
        ("gross_amount", "$1,250.00", "1250", True),
        ("gross_amount", "$1,250.00", "$1,250.50", False),
        ("gross_amount", "n/a", "n/a", False),
        ("contract_num", "No. 2010125", "2010125", True),
        ("advertiser", "Future  Forward", "FutureForward", True),
        ("advertiser", "Future Forward", "Future forward", False),
        (
            "tv_address",
            "400 Ardmore Blvd. Pittsburgh, PA",
            "400 Ardmore Blvd Pittsburgh PA",
            True,
        ),
    ],
)
def test_same(field, a, b, expected):
    assert same(field, a, b) is expected
    assert same(field, b, a) is expected


def test_amount():
    assert amount("$ 5,400.00") == 5400
    assert amount("none") is None


def token(text, start, x0, x1):
    return {
        "text": text,
        "bbox": [0, x0, 0.1, x1, 0.12],
        "segments": [[start, start + len(text)]],
    }


CUT = "Flight 06/02/20-06/08/20 end"
TOKENS = [
    token("Flight ", 0, 0.0, 0.1),
    token("06/02/", 7, 0.1, 0.2),
    token("20-06", 13, 0.2, 0.3),
    token("/08/20 ", 18, 0.3, 0.4),
    token("end", 25, 0.5, 0.6),
]


def test_dates_cut_by_the_scanner_are_whole_again():
    words = sorted(whole_dates(TOKENS, CUT), key=lambda w: w[2])
    assert [w[0] for w in words] == ["Flight", "06/02/20", "-", "06/08/20", "end"]
    assert [CUT[a:b] for _, _, (a, b) in words] == [w[0] for w in words]
    first, dash, second = (w[1] for w in words[1:4])
    assert first[0] == pytest.approx(0.1) and first[2] <= dash[0] + 1e-6
    assert dash[2] <= second[0] + 1e-6 and second[2] <= 0.4


@pytest.mark.parametrize(
    "label, spans, wanted",
    [
        ("06/02/", [[7, 13]], "06/02/20"),
        ("06/02/20-06", [[7, 18]], "06/02/20"),
        ("/08/20", [[18, 24]], "06/08/20"),
        ("end", [[25, 28]], "end"),
    ],
)
def test_cut_labels_are_completed(label, spans, wanted):
    text, spans = whole_label(CUT, label, spans)
    assert text == wanted
    assert CUT[spans[0][0] : spans[0][1]] == wanted


def page_from(rows, number=0):
    """Rows of words, spread over the page. Also returns the text."""
    words, boxes, spans, text = [], [], [], ""
    for r, row in enumerate(rows):
        for c, word in enumerate(row):
            words.append(word)
            boxes.append([c / 8, r / 20, c / 8 + 0.1, r / 20 + 0.02])
            spans.append((len(text), len(text) + len(word)))
            text += word + " "
    order = np.random.default_rng(0).permutation(len(words))  # the scanner's order means nothing
    page = make_page(number, *([x[i] for i in order] for x in (words, boxes, spans)))
    return page, text


def small_document():
    page, text = page_from(
        [
            ["Advertiser", "Future", "Forward", "Total", "$30.00"],
            ["WTAE", "News", "10/13/20", "10/19/20", "$10.00"],
            ["WTAE", "Sports", "10/13/20", "10/19/20", "$20.00"],
        ]
    )

    def at(word, turn=0):
        start = -1
        for _ in range(turn + 1):
            start = text.index(word, start + 1)
        return [[start, start + len(word)]]

    marks = [
        ("advertiser", None, at("Future Forward")),
        ("gross_amount", None, at("$30.00")),
    ]
    items = []
    for n, (name, price) in enumerate([("News", "$10.00"), ("Sports", "$20.00")]):
        values = ["WTAE", name, "10/13/20", "10/19/20", price]
        items.append(dict(zip(ITEM, values, strict=True)))
        turns = [n, 0, n, n, 0]
        marks += [(f, n, at(v, t)) for f, v, t in zip(ITEM, values, turns, strict=True)]
    header = {"advertiser": ["Future Forward"], "gross_amount": ["$30.00"]}
    return Document("a.pdf", None, [page], header, items, marks)


def test_rows_come_back_in_reading_order():
    page = small_document().pages[0]
    assert page.words[:5] == ["Advertiser", "Future", "Forward", "Total", "$30.00"]
    assert page.rows.tolist() == [0] * 5 + [1] * 5 + [2] * 5


def perfect_scores(document, sure=0.99):
    scores = []
    for page in document.pages:
        tags, starts = word_labels(document, page)
        table = np.full((len(tags), len(TAGS)), (1 - sure) / (len(TAGS) - 1))
        table[np.arange(len(tags)), tags] = sure
        scores.append((table, starts))
    return scores


def texts(reading):
    lines = [{k: v.text for k, v in i.values.items()} for i in reading.items]
    return {k: v.text for k, v in reading.header.items()}, lines


def test_labels_and_reading_fit_together():
    document = small_document()
    header, lines = texts(read(document.pages, perfect_scores(document)))
    assert header["advertiser"] == "Future Forward"
    assert header["agency"] == ""
    assert lines == document.items


def test_page_text_goes_there_and_back():
    document = small_document()
    text = write_page(document, document.pages[0])
    pieces = [(i, i + 1, 0.9) for i in range(len(text))]
    reading = join_pages([read_page(text, pieces)])
    header, lines = texts(reading)
    assert lines == document.items and header["gross_amount"] == "$30.00"
    assert f1([document], {"a.pdf": (header, lines)})["micro"] == 1


def test_sureness_is_the_weakest_token():
    text = "advertiser: Future Forward\nagency: -\nlines:\nA | B | - | - | $5"
    pieces = [(0, 12, 0.5), (12, 18, 0.9), (18, 26, 0.7), (26, 60, 1.0)]
    header, items = read_page(text, pieces)
    assert header["advertiser"].sure == 0.7
    assert header["agency"].text == ""
    assert set(items[0].values) == {"channel", "program_desc", "sub_amount"}


def test_text_cut_off_half_way_keeps_whole_rows():
    text = "advertiser: X\nlines:\nA | B | 1 | 2 | 3\nA | B |"
    _, items = read_page(text, [(0, len(text), 1.0)])
    assert len(items) == 1


def test_two_different_texts_compete():
    one = choose("advertiser", [Value("A", 0.9), Value("A", 0.9)], 0.0)
    two = choose("advertiser", [Value("A", 0.9), Value("B", 0.9)], 0.0)
    assert one.sure > 0.98 and two.sure < 0.1
    assert two.others


def test_right_header_counts_missed_fields():
    document = small_document()
    assert right_header(document, "agency", "")
    assert not right_header(document, "agency", "Someone")
    assert not right_header(document, "advertiser", "")


def test_a_line_is_used_once():
    line = small_document().items[0]
    assert match_items([line, line], [line]) == [True, False]
    assert match_items([{**line, "channel": "X"}], [line]) == [False]


def test_impossible_and_missing_values_never_pass():
    assert plausible("gross_amount", "$5,950.00") and plausible("gross_amount", "$ 285.00")
    assert not plausible("gross_amount", "$5,950,00") and not plausible("gross_amount", "")
    assert plausible("flight_to", "10/12/20") and not plausible("flight_to", "20/12/20")
    assert plausible("agency", "") and plausible("sub_amount", "")
    reading = reading_of()
    reading.header |= {"flight_from": Value("20/12/20", 1.0), "flight_to": Value("", 1.0)}
    why = {field: why for _, field, *_, why in decide(reading, {"numbers": 0.5})}
    assert why["flight_from"] == "looks wrong" and why["flight_to"] == "not found"


def test_upper_bound():
    assert upper_bound(0, 299) <= 0.01 < upper_bound(0, 298)
    assert upper_bound(5, 5) == 1


def test_lower_bound():
    assert lower_bound(0, 50) == 0
    assert lower_bound(3, 60) > 0.01 > lower_bound(1, 60)


def test_limit_keeps_the_promise():
    rng = np.random.default_rng(0)
    broken = 0
    for _ in range(200):
        sure = rng.random(2000)
        right = rng.random(2000) > 0.1 * (1 - sure)  # the true error at a limit t is 5% * (1 - t)
        limit = choose_limit(sure, right)
        broken += limit is not None and 0.05 * (1 - limit) > 0.01
    assert broken <= 0.05 * 200 + 5


def test_no_limit_without_enough_cases():
    assert choose_limit([1.0] * 100, [True] * 100) is None
    assert choose_limit([1.0] * 1000, [False] * 1000) is None


def reading_of(total="$30.00", sure=0.99):
    header = {name: Value("", 0.99) for name in HEADER}
    header |= {f: Value("09/07/26", 0.99) for f in ("flight_from", "flight_to")}
    header |= {"contract_num": Value("4471902", 0.99), "gross_amount": Value(total, sure)}
    values = [{"channel": Value("A", sure), "sub_amount": Value(p, sure)} for p in ("$10", "$20")]
    return Reading(header, [Item(v) for v in values])


def test_desk_sends_unsure_values_to_a_person():
    desk = Desk()
    desk.add("1", "a.pdf", reading_of(sure=0.5), {"numbers": 0.9, "texts": 0.9, "lines": 0.9})
    waiting = desk.waiting()
    # The amounts of the two lines pass without being sure, because they add up to the total.
    assert {w["field"] for w in waiting} == {"gross_amount", "channel"}
    for value in waiting:
        desk.answer(value["id"], value["text"] if value["field"] != "channel" else "B", "asha")
    assert desk.document("1")["state"] == "done"
    assert desk.counts()["corrected"] == 2
    assert sorted(right for *_, right in desk.seen()) == [False, False, True]


def test_line_amounts_pass_when_they_add_up():
    def passed(reading):
        limits = {"numbers": 0.9, "texts": 0.9, "lines": None}
        return {field for line, field, *_, why in decide(reading, limits) if line == 0 and not why}

    assert passed(reading_of()) == {"sub_amount"}
    assert passed(reading_of(total="$31.00")) == set()
    assert passed(replace(reading_of(), known=False)) == set()
    # A reader that takes the total for the only line adds up too, and proves nothing.
    alone = reading_of(total="$10.00")
    alone.items.pop()
    assert not amounts_proved(alone)
    assert passed(alone) == set()


def test_values_pass_only_when_both_readers_agree():
    document = small_document()
    small = read(document.pages, perfect_scores(document, 0.99))
    other = read(document.pages, perfect_scores(document, 0.4))
    other.header["advertiser"].text = "Past Forward"
    both = combine(small, other, document.pages)
    assert both.header["advertiser"].sure > 0.5  # one reader is still quite sure
    assert blocked(both, "advertiser") == "readers differ"
    limits = {"numbers": 0.1, "texts": 0.1, "lines": None}
    why = {field: why for line, field, *_, why in decide(both, limits) if line is None}
    assert why["advertiser"] == "readers differ"
    # The measurement follows the same rule as the service.
    assert {c.field: c.sure for c in cases(document, both)}["advertiser"] == 0


@pytest.mark.parametrize(
    "field, a, b",
    [("flight_from", "06/08/20", "08/06/20"), ("tv_address", "PO Box 4197", "PO Box 4107")],
)
def test_almost_the_same_is_not_agreement(field, a, b):
    assert same(field, a, b)  # the benchmark forgives this
    first, second = reading_of(), reading_of()
    first.header[field], second.header[field] = Value(a, 0.99), Value(b, 0.99)
    assert not combine(first, second, small_document().pages).header[field].agreed


def test_desk_does_not_trust_lines_that_do_not_add_up():
    desk = Desk()
    desk.add("1", "a.pdf", reading_of(total="$31.00"), {"numbers": 0.9, "texts": 0.9, "lines": 0.9})
    assert {w["field"] for w in desk.waiting()} == {
        "gross_amount",
        "channel",
        "sub_amount",
    }


def test_every_waiting_value_has_a_reason():
    desk, limits = Desk(), {"numbers": 0.9, "texts": 0.995, "lines": None}
    desk.add("1", "a.pdf", reading_of(), limits)
    desk.add("2", "b.pdf", replace(reading_of(), known=False), limits)
    why = {(w["document"], w["field"]): w["why"] for w in desk.waiting()}
    assert why["1", "advertiser"] == "not sure enough"
    assert why["1", "channel"] == "always checked"
    assert ("1", "gross_amount") not in why
    # The station is blank in this reading. That has its own reason, see the test after this one.
    assert why.pop(("2", "property")) == "not found"
    assert {reason for (name, _), reason in why.items() if name == "2"} == {"new form"}


def test_a_blank_station_on_a_new_form_comes_first():
    desk, new, limits = Desk(), replace(reading_of(), known=False), {"numbers": 0.9, "texts": 0.9}
    new.header["property"] = Value("", 0.99)
    desk.add("1", "a.pdf", new, limits)
    first = desk.waiting()[0]
    assert (first["field"], first["why"], first["sure"]) == ("property", "not found", 0.0)
    known = reading_of()
    known.header["property"] = Value("", 0.99)
    desk.add("2", "b.pdf", known, limits)
    assert "property" not in {w["field"] for w in desk.waiting() if w["document"] == "2"}


def test_the_first_person_who_answers_wins():
    desk = Desk()
    desk.add("1", "a.pdf", reading_of(), {})
    value = desk.waiting()[0]["id"]
    desk.answer(value, "X", "asha")
    with pytest.raises(AlreadyAnswered):
        desk.answer(value, "Y", "ravi")
    assert desk.answer(value, "Z", "asha") == "corrected"


def test_desk_without_limits_approves_nothing():
    desk = Desk()
    desk.add("1", "a.pdf", reading_of(), {})
    assert "approved" not in desk.counts()


def test_desk_shows_some_approved_values_anyway():
    desk = Desk()
    for n in range(40):
        desk.add(
            str(n),
            "a.pdf",
            reading_of(),
            {"numbers": 0.9, "texts": 0.9, "lines": 0.9},
            checked=0.2,
        )
    counts = desk.counts()
    assert 0.1 < counts["waiting"] / sum(counts.values()) < 0.3


def test_fields_have_tags():
    assert len(TAGS) == 1 + 2 * len(FIELDS)


def test_invented_values_are_not_on_the_page():
    pages = small_document().pages
    assert printed(Value("Future Forward", 1.0), pages) is not None
    assert printed(Value("Past Forward", 1.0), pages) is None
    assert printed(Value("Future Forward", 1.0, page=3), pages) is None


def test_two_readers_agree_or_ask():
    document = small_document()
    small = read(document.pages, perfect_scores(document, 0.9))
    vision = read(document.pages, perfect_scores(document, 0.9))
    vision.header["gross_amount"].text = "$20.00"
    both = combine(small, vision, document.pages)
    assert both.header["advertiser"].sure > 0.97
    assert both.header["gross_amount"].sure < 0.2
    assert texts(both)[1] == document.items
    assert both.items[0].sure > small.items[0].sure


def test_a_new_form_goes_to_a_person():
    desk, reading = Desk(), reading_of()
    reading.known = False
    desk.add("1", "a.pdf", reading, {"numbers": 0.9, "texts": 0.9, "lines": 0.9})
    assert "approved" not in desk.counts()
    assert not desk.document("1")["known"]


def test_known_forms_are_recognised(tmp_path):
    page = small_document().pages[0]
    other, _ = page_from([["Entirely", "different", "words", "stand", "here"]])
    forms = KnownForms([form_words(page)] * 2 + [{"noise@1"}] * 3, least=0.5)
    forms.save(tmp_path / "forms.json")
    forms = KnownForms.load(tmp_path / "forms.json")
    assert forms.likeness(page) == pytest.approx(1)
    assert forms.knows(page) and not forms.knows(other)


def test_moving_a_page_keeps_its_order():
    page = small_document().pages[0]
    before = places_of(page)
    after = moved(before, np.random.default_rng(1))
    assert (before != after).any()
    same_row = page.rows == 1
    assert (np.diff(after[same_row, 0]) >= 0).all()
    assert after.min() >= 0 and after.max() < 128


def in_order(tokens):
    return sorted(tokens, key=lambda t: (t["text"], *np.round(t["bbox"][2:0:-1], 2)))


@pytest.mark.parametrize("says", [0, 90, 180, 270])
@pytest.mark.parametrize("lies", [0, 90, 180, 270])
def test_words_are_upright_however_the_page_lies(lies, says):
    """Some pages lie on their side, and not all of them say so."""
    page = pdfium.PdfDocument(EXAMPLE)[0]
    straight = in_order(words_of(page)[0])
    if lies:
        c, s = {90: (0, 1), 180: (-1, 0), 270: (0, -1)}[lies]
        width, height = page.get_size()
        right = {90: height, 180: width, 270: 0}[lies]
        up = {90: 0, 180: height, 270: width}[lies]
        for thing in page.get_objects():
            thing.transform(pdfium.PdfMatrix(c, s, -s, c, right, up))
        if lies != 180:
            page.set_mediabox(0, 0, height, width)
        page.gen_content()
    page.set_rotation(says)
    tokens = in_order(words_of(page)[0])
    assert [t["text"] for t in tokens] == [t["text"] for t in straight]
    boxes = [np.array([t["bbox"][1:] for t in found]) for found in (tokens, straight)]
    assert np.abs(boxes[0] - boxes[1]).max() < 0.02

    ink = np.asarray(upright(page, 2).convert("L")) < 128
    high, wide = ink.shape
    inked = [
        ink[int(y0 * high) : int(y1 * high) + 1, int(x0 * wide) : int(x1 * wide) + 1].any()
        for x0, y0, x1, y1 in boxes[0]
    ]
    assert np.mean(inked) > 0.99


def test_words_are_cut_like_the_scanner_does():
    found = [t["text"] for t in words_of(pdfium.PdfDocument(EXAMPLE)[0])[0]]
    at = found.index("Trade")
    assert found[at - 2 : at + 1] == ["Cash", "/", "Trade"]
    assert "$" in found and "1,400.00" in found and "09/07/26" in found


@pytest.mark.parametrize("gpu", [True, False])
def test_the_limits_fit_the_readers_that_took_part(gpu):
    """Without a GPU the small reader works alone, and then only its own limits hold."""

    class Small:
        def scores(self, pages):
            nothing = [np.eye(len(TAGS))[np.zeros(len(p.words), int)] for p in pages]
            return [(tags, np.zeros(len(tags))) for tags in nothing]

    class Vision:
        def read(self, path):
            if not gpu:
                raise RuntimeError("no GPU minutes left")
            return reading_of()

    engine = Engine.__new__(Engine)
    engine.small, engine.vision, engine.forms = Small(), Vision(), None
    engine.limits, engine.limits_with_vision = {"texts": None}, {"texts": 0.99}
    reading = engine(EXAMPLE)
    assert reading.limits["texts"] == (0.99 if gpu else None)
    assert ("only" in reading.readers) is not gpu
    # A reading with its own limits is judged by those.
    sure = replace(reading_of(), known=True, limits={})
    assert all(why for *_, why in decide(sure, {"numbers": 0.0, "texts": 0.0, "lines": 0.0}))


def test_a_saved_reading_reads_like_a_new_one():
    """The page shows it for the made-up examples to visitors without GPU time."""
    for path in sorted((Path(EXAMPLE).parent).glob("*.json")):
        reading = saved_reading(json.loads(path.read_text()))
        assert reading.header["contract_num"].text == "4471902"
        assert reading.readers == "the vision model"

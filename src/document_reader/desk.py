"""The review desk: what was read, what was approved, what a person corrected."""

import json
import sqlite3
import threading
import time
import zlib

from .approve import decide, lower_bound, sums_agree, upper_bound
from .fields import same

TABLES = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, name TEXT, known INTEGER, added REAL, sums INTEGER, state TEXT);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY, document TEXT REFERENCES documents(id), line INTEGER, field TEXT,
    text TEXT, sure REAL, page INTEGER, box TEXT, why TEXT, state TEXT, final TEXT, person TEXT, at REAL);
CREATE INDEX IF NOT EXISTS open_ones ON decisions(state, document);
"""


class AlreadyAnswered(Exception):
    """Somebody else has answered this value. Their answer stays."""


class Desk:
    """States of a value: approved (nobody looked), waiting, confirmed, corrected."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(TABLES)
        self.lock = threading.Lock()

    def add(self, key, name, reading, limits, checked=0):
        """Store a reading. `limits` has the lowest sureness per group: numbers, texts, lines.

        `checked` is the share of approved values that a person sees anyway. Without it nobody
        would notice when the approvals go wrong.
        """
        with self.lock, self.db:
            new = self.db.execute(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?, ?, 'open')",
                (key, name, reading.known, time.time(), sums_agree(reading)),
            )
            if not new.rowcount:
                return  # the same file was sent twice at the same moment: the first reading stays
            for n, (line, field, value, sure, why) in enumerate(decide(reading, limits)):
                draw = zlib.crc32(f"{key} {n}".encode()) / 2**32
                if not why and draw < checked:
                    why = "random check"
                self.db.execute(
                    "INSERT INTO decisions(document, line, field, text, sure, page, box, why, state)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (key, line, field, value.text, sure, value.page, json.dumps(value.box), why,
                     "waiting" if why else "approved"),
                )  # fmt: skip
            self._close_if_done(key)

    def _close_if_done(self, key):
        waiting = self.db.execute(
            "SELECT COUNT(*) FROM decisions WHERE document = ? AND state = 'waiting'",
            (key,),
        ).fetchone()[0]
        self.db.execute(
            "UPDATE documents SET state = ? WHERE id = ?",
            ("open" if waiting else "done", key),
        )

    def answer(self, decision, text, person):
        """A person confirms or corrects one value."""
        with self.lock, self.db:
            row = self.db.execute("SELECT * FROM decisions WHERE id = ?", (decision,)).fetchone()
            if row is None:
                raise KeyError(decision)
            if row["person"] not in (None, person):
                raise AlreadyAnswered(row["person"])
            state = "confirmed" if text == row["text"] else "corrected"
            self.db.execute(
                "UPDATE decisions SET state = ?, final = ?, person = ?, at = ? WHERE id = ?",
                (state, text, person, time.time(), decision),
            )
            self._close_if_done(row["document"])
            return state

    def waiting(self, most=50):
        """Values for a person, the least sure first."""
        rows = self.db.execute(
            "SELECT d.*, documents.name FROM decisions d JOIN documents ON documents.id = document"
            " WHERE d.state = 'waiting' ORDER BY sure LIMIT ?",
            (most,),
        )
        return [_plain(r) for r in rows]

    def document(self, key):
        found = self.db.execute("SELECT * FROM documents WHERE id = ?", (key,)).fetchone()
        if found is None:
            raise KeyError(key)
        rows = self.db.execute("SELECT * FROM decisions WHERE document = ? ORDER BY id", (key,))
        return {**dict(found), "values": [_plain(r) for r in rows]}

    def seen(self):
        """(field, sureness, was it right) for every value that a person looked at."""
        rows = self.db.execute("SELECT field, text, sure, final FROM decisions WHERE at > 0")
        return [
            (r["field"], r["sure"], r["text"] == r["final"] or _agree(r["field"], r)) for r in rows
        ]

    def quality(self, allowed=0.01):
        """How often the approvals are wrong, from the random checks that a person has answered.

        `broken` is True when so many were wrong that bad luck cannot explain it (95%).
        """
        rows = self.db.execute(
            "SELECT field, text, final FROM decisions WHERE why = 'random check' AND at > 0"
        ).fetchall()
        wrong = sum(r["text"] != r["final"] and not _agree(r["field"], r) for r in rows)
        return {
            "checked": len(rows),
            "wrong": wrong,
            "error_at_least": lower_bound(wrong, len(rows)),
            "error_at_most": upper_bound(wrong, len(rows)),
            "broken": lower_bound(wrong, len(rows)) > allowed,
        }

    def counts(self):
        rows = self.db.execute("SELECT state, COUNT(*) FROM decisions GROUP BY state")
        return dict(tuple(r) for r in rows)


def _agree(field, row):
    return bool(row["text"]) and bool(row["final"]) and same(field, row["text"], row["final"])


def _plain(row):
    row = dict(row)
    row["box"] = json.loads(row["box"] or "[]")
    return row

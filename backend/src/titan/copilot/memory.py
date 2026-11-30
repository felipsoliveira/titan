"""What the copilot remembers about a protein and about the cases it has seen.

Two layers, kept apart on purpose:

**Observations are recorded by the code.** Every analysis the copilot runs
leaves a row stating the tool, its parameters and its headline result, bound to
the structure it was run on. The model does not write these, so they cannot be
embellished: "5 waters within 3.5 Å of Mg²⁺ in 1ABC" is in the store because a
tool returned it.

**Notes are written by the model, at the user's request or its own initiative,**
and are labelled as notes. A note is a claim someone made; an observation is a
measurement. Recall returns both with their kind, so the answer can say which
it is leaning on.

Search is SQLite FTS5 over the text, filtered by structure when asked. No
embeddings: nothing here needs semantic similarity, and keyword search over a
few thousand short rows is inspectable, deterministic and dependency-free.

The store lives outside the project by default (`~/.titan/copilot`),
because "cases it has seen" are meant to carry from one protein to the next.
`TITAN_HOME` moves it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from titan import legacy
from typing import Any

KINDS = ("observation", "note", "case", "preference")


def default_path() -> Path:
    return legacy.home() / "copilot" / "memory.db"


def structure_key(label: str, sequences: list[str]) -> str:
    """A stable identity for "this protein", independent of the file's name.

    Built from the chain sequences, so the same protein opened from a different
    path — or fetched again — is the same protein, and two different proteins
    that happen to share a file name are not. Falls back to the label when
    there is no polymer.
    """
    material = "|".join(sorted(sequences)) or label
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query.

    Quoted tokens only: a question like `water coordination (Mg2+)` contains
    FTS5 syntax characters, and passing it through would turn punctuation into
    a query error.
    """
    tokens = [t for t in re.findall(r"[\w]+", text.lower()) if len(t) > 2]
    return " OR ".join(f'"{token}"' for token in dict.fromkeys(tokens))


class Memory:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        with self._lock, self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS proteins (
                    key TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    first_seen REAL NOT NULL,
                    last_seen REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    protein_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    data TEXT NOT NULL DEFAULT '{}',
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS entries_protein ON entries(protein_key);
                CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
                    text, tags, content='entries', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
                    INSERT INTO entries_fts(rowid, text, tags) VALUES (new.id, new.text, new.tags);
                END;
                CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
                    INSERT INTO entries_fts(entries_fts, rowid, text, tags)
                    VALUES ('delete', old.id, old.text, old.tags);
                END;
                """
            )

    # --------------------------------------------------------------- proteins

    def touch_protein(self, key: str, label: str, profile: dict[str, Any]) -> bool:
        """Register a protein; returns True when it had not been seen before."""
        now = time.time()
        with self._lock, self._db:
            row = self._db.execute("SELECT key FROM proteins WHERE key=?", (key,)).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO proteins(key,label,profile,first_seen,last_seen) VALUES (?,?,?,?,?)",
                    (key, label, json.dumps(profile), now, now),
                )
                return True
            self._db.execute(
                "UPDATE proteins SET label=?, profile=?, last_seen=? WHERE key=?",
                (label, json.dumps(profile), now, key),
            )
            return False

    def protein(self, key: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM proteins WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        return {
            "key": row["key"], "label": row["label"],
            "profile": json.loads(row["profile"]),
            "first_seen": row["first_seen"], "last_seen": row["last_seen"],
        }

    def proteins(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT key,label,last_seen FROM proteins ORDER BY last_seen DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- entries

    def add(
        self, protein_key: str, kind: str, text: str, *,
        tags: list[str] | None = None, source: str = "", data: dict | None = None,
    ) -> int:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        text = text.strip()
        if not text:
            raise ValueError("an empty memory is not stored")
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT INTO entries(protein_key,kind,text,tags,source,data,created) "
                "VALUES (?,?,?,?,?,?,?)",
                (protein_key, kind, text[:2000], " ".join(tags or []), source,
                 json.dumps(data or {}), time.time()),
            )
            return int(cursor.lastrowid or 0)

    def forget(self, entry_id: int) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute("DELETE FROM entries WHERE id=?", (entry_id,))
            return cursor.rowcount > 0

    def for_protein(self, key: str, *, limit: int = 20, kinds: tuple[str, ...] = KINDS):
        marks = ",".join("?" for _ in kinds)
        rows = self._db.execute(
            f"SELECT * FROM entries WHERE protein_key=? AND kind IN ({marks}) "
            "ORDER BY created DESC LIMIT ?",
            (key, *kinds, limit),
        ).fetchall()
        return [self._entry(r) for r in rows]

    def search(
        self, query: str, *, protein_key: str | None = None,
        exclude_protein: str | None = None, limit: int = 8,
    ) -> list[dict[str, Any]]:
        match = _fts_query(query)
        if not match:
            return []
        sql = (
            "SELECT e.*, bm25(entries_fts) AS rank FROM entries_fts "
            "JOIN entries e ON e.id = entries_fts.rowid WHERE entries_fts MATCH ?"
        )
        args: list[Any] = [match]
        if protein_key is not None:
            sql += " AND e.protein_key = ?"
            args.append(protein_key)
        if exclude_protein is not None:
            sql += " AND e.protein_key != ?"
            args.append(exclude_protein)
        sql += " ORDER BY rank LIMIT ?"
        args.append(limit)
        return [self._entry(r) for r in self._db.execute(sql, args).fetchall()]

    def _entry(self, row: sqlite3.Row) -> dict[str, Any]:
        protein = self._db.execute(
            "SELECT label FROM proteins WHERE key=?", (row["protein_key"],)
        ).fetchone()
        return {
            "id": row["id"], "kind": row["kind"], "text": row["text"],
            "tags": row["tags"].split() if row["tags"] else [],
            "source": row["source"], "protein_key": row["protein_key"],
            "protein": protein["label"] if protein else "",
            "created": row["created"],
        }

    def close(self) -> None:
        with self._lock:
            self._db.close()

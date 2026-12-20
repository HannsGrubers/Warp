"""Durable plan admission and job transitions, one catalog per trusted profile.

The host serializes mutations, including across pipe request threads. A job and
its idempotency key are published in the same SQLite commit. The worker remains
the only owner of the reconstruction's project.warp file.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from automation.policy import Problem, canonical, check_entry

TERMINAL = frozenset(("succeeded", "partial", "cancelled", "failed", "interrupted"))


def now():
    return round(time.time(), 3)


def new_id(prefix):
    return prefix + "_" + uuid.uuid4().hex


class Ledger:
    def __init__(self, profile):
        self.profile = profile
        self.wake = threading.Condition(threading.RLock())
        catalog = profile.state / (profile.name + ".sqlite3")
        for suffix in ("", "-journal", "-wal", "-shm"):
            path = catalog.with_name(catalog.name + suffix)
            if path.exists():
                check_entry(path)
        self.db = sqlite3.connect(catalog, timeout=10, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS plans(
                id TEXT PRIMARY KEY, expires REAL NOT NULL, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                request_key TEXT UNIQUE NOT NULL, signature TEXT NOT NULL,
                state TEXT NOT NULL, summary TEXT NOT NULL, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL REFERENCES jobs(id),
                body TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_job ON events(job,seq);
            CREATE INDEX IF NOT EXISTS job_state ON jobs(state,seq);
        """)

    def close(self):
        with self.wake:
            self.db.close()

    def plan(self, body):
        pid = new_id("p")
        expiry = now() + self.profile.limits["plan_ttl_seconds"]
        body = dict(body, profile_signature=self.profile.signature)
        with self.wake, self.db:
            self.db.execute("DELETE FROM plans WHERE expires<=?", (now(),))
            if self.db.execute("SELECT count(*) FROM plans").fetchone()[0] >= 256:
                raise Problem("PLAN_LIMIT", "Wait for outstanding plans to expire.", retryable=True)
            self.db.execute("INSERT INTO plans VALUES (?,?,?)", (pid, expiry, canonical(body)))
        return dict(
            state="ready",
            plan_id=pid,
            expires_at_unix=expiry,
            digest=body["digest"],
            **body["details"],
        )

    def get_plan(self, pid, expected):
        with self.wake:
            r = self.db.execute("SELECT * FROM plans WHERE id=?", (pid,)).fetchone()
        if r is None or r["expires"] <= now():
            raise Problem("PLAN_EXPIRED", "Inspect the input again before submission.")
        body = json.loads(r["body"])
        if body.get("profile_signature") != self.profile.signature:
            raise Problem("PROFILE_CHANGED", "Make a fresh plan using the current profile.")
        if body["digest"] != expected:
            raise Problem("PLAN_MISMATCH", "Use the digest returned for this plan.")
        return body

    def previous(self, key, signature):
        with self.wake:
            row = self.db.execute(
                "SELECT signature,summary FROM jobs WHERE request_key=?", (key,)
            ).fetchone()
            if row is None:
                return None
            if row["signature"] != signature:
                raise Problem(
                    "CONFLICT",
                    "That key already identifies different work. Use the original request or a new key.",
                )
            return dict(json.loads(row["summary"]), replayed=True)

    def submit(self, body, key, signature):
        with self.wake:
            with self.db:
                # Serialize before checking either constraint. A second adapter
                # may have submitted while the first rechecked its inputs.
                self.db.execute("BEGIN IMMEDIATE")
                prior = self.previous(key, signature)
                if prior:
                    return prior
                size = self.db.execute(
                    "SELECT count(*) FROM jobs WHERE state IN ('queued','running','cancelling','publishing')"
                ).fetchone()[0]
                if size >= self.profile.limits["max_jobs"]:
                    raise Problem("QUEUE_FULL", "The configured queue is full.", retryable=True)
                jid = new_id("j")
                stamp = now()
                info = body["details"]
                summary = dict(
                    job_id=jid,
                    operation=info["operation"],
                    trainer=info.get("resolved", {}).get("trainer"),
                    planned_views=info.get("resolved", {}).get("planned_views"),
                    source_kind=info.get("resolved", {}).get("kind"),
                    state="queued",
                    stage="waiting",
                    created_unix=stamp,
                    updated_unix=stamp,
                    progress=None,
                    can_finish=False,
                    output_root=info["output_root"],
                    formats=info["formats"],
                    warnings=info.get("warnings", []),
                    request_digest=body["digest"],
                    poll_after_ms=1500,
                    artifacts=[],
                )
                if body.get("profile_signature", self.profile.signature) != self.profile.signature:
                    raise Problem("PROFILE_CHANGED", "Recheck the current input and output roots.")
                body = dict(body, profile_signature=self.profile.signature)
                self.db.execute(
                    "INSERT INTO jobs(id,request_key,signature,state,summary,body) VALUES(?,?,?,?,?,?)",
                    (jid, key, signature, "queued", canonical(summary), canonical(body)),
                )
                self._event(jid, dict(kind="state", state="queued", stage="waiting"))
            self.wake.notify_all()
        return dict(summary, replayed=False)

    def _event(self, jid, record):
        self.db.execute(
            "INSERT INTO events(job,body) VALUES(?,?)",
            (jid, canonical(dict(record, at_unix=now()))),
        )
        # Only keep the most recent event window for MCP. The worker's
        # original append-only JSONL is still part of the private project.
        seq = self.db.execute("SELECT last_insert_rowid()").fetchone()[0]
        if seq % 256 == 0:
            self.db.execute(
                "DELETE FROM events WHERE job=? AND seq<(SELECT seq FROM events WHERE job=? ORDER BY seq DESC LIMIT 1 OFFSET 4095)",
                (jid, jid),
            )

    def get(self, jid):
        with self.wake:
            row = self.db.execute("SELECT summary FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row:
                raise Problem("NOT_FOUND", "Unknown job in this profile.")
            return json.loads(row[0])

    def body(self, jid):
        with self.wake:
            row = self.db.execute("SELECT body FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row:
                raise Problem("NOT_FOUND", "Unknown job in this profile.")
            return json.loads(row[0])

    def change(self, jid, *, event=None, **fields):
        with self.wake:
            data = self.get(jid)
            if data["state"] in TERMINAL:
                return data
            ending = fields.get("state") in TERMINAL
            if data["state"] == "cancelling" and not ending:
                fields.pop("state", None)
                fields["can_finish"] = False
            if data.get("finish_requested"):
                fields["can_finish"] = False
            data.update(**fields, updated_unix=now())
            if ending:
                data.update(can_finish=False, poll_after_ms=0, finished_unix=now())
                if "started_unix" in data:
                    data["wall_seconds"] = round(data["finished_unix"] - data["started_unix"], 3)
            with self.db:
                self.db.execute(
                    "UPDATE jobs SET summary=?,state=? WHERE id=?",
                    (canonical(data), data["state"], jid),
                )
                self._event(
                    jid, event or dict(kind="state", state=data["state"], stage=data["stage"])
                )
            self.wake.notify_all()
            return data

    def next_job(self):
        with self.wake:
            row = self.db.execute(
                "SELECT id FROM jobs WHERE state='queued' ORDER BY seq LIMIT 1"
            ).fetchone()
            return row[0] if row else None

    def claim(self, jid):
        with self.wake:
            data = self.get(jid)
            if data["state"] != "queued":
                return False
            self.change(
                jid,
                state="running",
                stage="admission",
                started_unix=now(),
                queue_seconds=round(now() - data["created_unix"], 3),
            )
            return True

    def recover(self, reconcile=None):
        """Only called after this process has acquired the profile's host lease."""
        with self.wake:
            previous = self.db.execute(
                "SELECT id FROM jobs WHERE state IN ('running','publishing','cancelling')"
            ).fetchall()
            for row in previous:
                report = reconcile(self.get(row[0])) if reconcile else {}
                self.change(
                    row[0],
                    state="interrupted",
                    **report,
                    error=Problem(
                        "HOST_INTERRUPTED",
                        "The previous host stopped. Inspect any verified outputs before retrying.",
                    ).payload(),
                )

    def status(self, jid, cursor=0, wait_ms=0):
        until = time.monotonic() + wait_ms / 1000.0
        with self.wake:
            while True:
                data = self.get(jid)
                events = self.db.execute(
                    "SELECT seq,body FROM events WHERE job=? AND seq>? ORDER BY seq LIMIT 51",
                    (jid, cursor),
                ).fetchall()
                left = until - time.monotonic()
                if events or left <= 0 or data["state"] in TERMINAL:
                    break
                self.wake.wait(left)
            records = [dict(seq=r["seq"], **json.loads(r["body"])) for r in events[:50]]
            if data["state"] == "queued":
                data["queue_position"] = self.db.execute(
                    "SELECT count(*) FROM jobs WHERE state='queued' AND seq<=(SELECT seq FROM jobs WHERE id=?)",
                    (jid,),
                ).fetchone()[0]
            if data["state"] not in TERMINAL and data.get("started_unix"):
                data["wall_seconds"] = max(0, round(now() - data["started_unix"], 3))
            return dict(
                data,
                events=records,
                next_cursor=records[-1]["seq"] if records else cursor,
                more_events=len(events) > 50,
            )

    def listing(self, args):
        query = "SELECT seq,summary FROM jobs WHERE seq<?"
        values = [args.cursor if args.cursor is not None else 2**63 - 1]
        if args.state:
            query += " AND state=?"
            values.append(args.state)
        with self.wake:
            rows = self.db.execute(
                query + " ORDER BY seq DESC LIMIT ?", (*values, args.limit + 1)
            ).fetchall()
        short = (
            "job_id",
            "operation",
            "trainer",
            "source_kind",
            "state",
            "stage",
            "created_unix",
            "updated_unix",
            "progress",
            "stop_reason",
            "step",
            "directory",
            "formats",
        )
        jobs = [
            {k: v for k, v in json.loads(r["summary"]).items() if k in short}
            for r in rows[: args.limit]
        ]
        return dict(
            jobs=jobs, next_cursor=rows[args.limit - 1]["seq"] if len(rows) > args.limit else None
        )

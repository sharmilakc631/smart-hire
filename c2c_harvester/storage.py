import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

DB_DEFAULT_PATH = os.path.join(os.getcwd(), "c2c_jobs.db")


@contextmanager
def db_conn(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path or DB_DEFAULT_PATH)
    try:
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with db_conn(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                url TEXT,
                title TEXT,
                content TEXT,
                posted_at TEXT,
                recruiter_email TEXT,
                recruiter_phone TEXT,
                role_category TEXT,
                rate_min REAL,
                rate_max REAL,
                visa_pref TEXT,
                content_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(content_hash)
            );
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_jobs_posted_at ON jobs(posted_at);
            """
        )


def hash_content(source: str, url: Optional[str], title: Optional[str], content: Optional[str]) -> str:
    h = hashlib.sha256()
    h.update((source or "").encode("utf-8"))
    h.update((url or "").encode("utf-8"))
    h.update((title or "").encode("utf-8"))
    h.update((content or "").encode("utf-8"))
    return h.hexdigest()


def upsert_job(job: Dict, db_path: Optional[str] = None) -> bool:
    """Insert a job if not duplicate by content_hash. Returns True if inserted."""
    with db_conn(db_path) as conn:
        cur = conn.cursor()
        now = datetime.utcnow().isoformat()
        content_hash = job.get("content_hash") or hash_content(
            job.get("source", ""), job.get("url"), job.get("title"), job.get("content")
        )
        try:
            cur.execute(
                """
                INSERT INTO jobs (
                    source, url, title, content, posted_at, recruiter_email,
                    recruiter_phone, role_category, rate_min, rate_max, visa_pref,
                    content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.get("source"),
                    job.get("url"),
                    job.get("title"),
                    job.get("content"),
                    job.get("posted_at"),
                    job.get("recruiter_email"),
                    job.get("recruiter_phone"),
                    job.get("role_category"),
                    job.get("rate_min"),
                    job.get("rate_max"),
                    job.get("visa_pref"),
                    content_hash,
                    now,
                ),
            )
            return True
        except sqlite3.IntegrityError:
            return False


def query_recent(hours: int, db_path: Optional[str] = None) -> List[sqlite3.Row]:
    with db_conn(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM jobs
            WHERE datetime(posted_at) >= datetime('now', ?)
            ORDER BY datetime(posted_at) DESC
            """,
            (f"-{hours} hours",),
        )
        return cur.fetchall()


def export_rows(rows: List[sqlite3.Row], fmt: str, out_path: str) -> None:
    fmt_lower = fmt.lower()
    if fmt_lower == "csv":
        import csv

        if not rows:
            # create empty file with header
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([c for c in [
                    "id","source","url","title","content","posted_at","recruiter_email","recruiter_phone","role_category","rate_min","rate_max","visa_pref","created_at"
                ]])
            return
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(rows[0].keys())
            for r in rows:
                writer.writerow([r[k] for k in rows[0].keys()])
    elif fmt_lower == "json":
        import json

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([dict(r) for r in rows], f, ensure_ascii=False, indent=2)
    else:
        raise ValueError("Unsupported format: " + fmt)
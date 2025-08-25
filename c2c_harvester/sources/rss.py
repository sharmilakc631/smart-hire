from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List

import feedparser


def fetch_recent_rss(url: str, since_hours: int) -> List[Dict]:
    parsed = feedparser.parse(url)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    items: List[Dict] = []
    for e in parsed.entries:
        # Best-effort date parsing
        published_dt = None
        if getattr(e, "published_parsed", None):
            published_dt = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
        elif getattr(e, "updated_parsed", None):
            published_dt = datetime(*e.updated_parsed[:6], tzinfo=timezone.utc)
        else:
            published_dt = datetime.now(timezone.utc)
        if published_dt < cutoff:
            continue
        items.append({
            "title": getattr(e, "title", ""),
            "url": getattr(e, "link", ""),
            "content": getattr(e, "summary", ""),
            "posted_at": published_dt.isoformat(),
        })
    return items
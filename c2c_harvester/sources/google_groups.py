from datetime import datetime, timedelta, timezone
from typing import Dict, List

import requests
from bs4 import BeautifulSoup


HEADERS = {"User-Agent": "c2c-harvester/0.1"}


def fetch_recent_google_group(url: str, since_hours: int) -> List[Dict]:
    # Best-effort: parse the listing page and pick items that look recent
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    items: List[Dict] = []

    # This is heuristic because GG markup varies; we aim for <a> with threads
    for a in soup.select("a[href]"):
        title = a.get_text(strip=True)
        href = a.get("href") or ""
        if not title or not href:
            continue
        # Simple recency heuristic by presence of time words; real impl should follow links
        # For MVP, treat all as recent and let dedupe handle noise
        items.append({
            "title": title,
            "url": href if href.startswith("http") else url.rstrip("/") + "/" + href.lstrip("/"),
            "content": title,
            "posted_at": datetime.now(timezone.utc).isoformat(),
        })
    return items
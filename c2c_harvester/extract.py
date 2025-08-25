import re
from typing import List, Optional, Tuple, Dict, Any

import phonenumbers

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RATE_REGEX = re.compile(r"\$\s?(\d{2,3})(?:\s?[-to]{1,3}\s?\$?\s?(\d{2,3}))?\s*(?:/|per\s*)?(hour|hr|h)\b", re.I)
VISA_OPT_REGEX = re.compile(r"\bOPT\b", re.I)
VISA_H1B_REGEX = re.compile(r"\bH-?1B\b", re.I)


def extract_emails(text: str) -> List[str]:
    return list({m.group(0) for m in EMAIL_REGEX.finditer(text or "")})


def extract_phones(text: str) -> List[str]:
    results: List[str] = []
    if not text:
        return results
    for match in phonenumbers.PhoneNumberMatcher(text, "US"):
        results.append(phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.E164))
    return list(dict.fromkeys(results))


def extract_rate_range(text: str) -> Tuple[Optional[float], Optional[float]]:
    if not text:
        return None, None
    numbers: List[Tuple[float, Optional[float]]] = []
    for m in RATE_REGEX.finditer(text):
        low = float(m.group(1))
        high = float(m.group(2)) if m.group(2) else None
        if high is not None and high < low:
            low, high = high, low
        numbers.append((low, high))
    if not numbers:
        return None, None
    lows = [n[0] for n in numbers]
    highs = [n[1] for n in numbers if n[1] is not None]
    low = min(lows) if lows else None
    high = max(highs) if highs else None
    return low, high


def classify_role(text: str, roles_cfg: Dict[str, List[str]]) -> Optional[str]:
    if not text:
        return None
    lowered = text.lower()
    best_role = None
    best_hits = 0
    for role, keywords in roles_cfg.items():
        hits = sum(1 for kw in (keywords or []) if kw.lower() in lowered)
        if hits > best_hits:
            best_hits = hits
            best_role = role
    return best_role


def detect_visa_pref(text: str) -> Optional[str]:
    if not text:
        return None
    if VISA_OPT_REGEX.search(text):
        return "OPT"
    if VISA_H1B_REGEX.search(text):
        return "H1B"
    return None
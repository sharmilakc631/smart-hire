import email
import imaplib
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from ..config import getenv_str


def _imap_login(host: str, port: int, ssl: bool, username_env: str, password_env: str) -> imaplib.IMAP4:
    if ssl:
        client = imaplib.IMAP4_SSL(host, port)
    else:
        client = imaplib.IMAP4(host, port)
    username = getenv_str(username_env)
    password = getenv_str(password_env)
    if not username or not password:
        raise ValueError("IMAP credentials are not set in environment variables")
    client.login(username, password)
    return client


def fetch_recent_imap(host: str, port: int, ssl: bool, mailbox: str, since_hours: int,
                      username_env: str, password_env: str) -> List[Dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    date_str = cutoff.strftime("%d-%b-%Y")

    client = _imap_login(host, port, ssl, username_env, password_env)
    try:
        client.select(mailbox)
        # Search SINCE date; later we filter by internaldate if needed
        typ, data = client.search(None, f'(SINCE {date_str})')
        if typ != 'OK':
            return []
        ids = data[0].split()
        results: List[Dict] = []
        for msg_id in ids[-500:]:  # cap for performance
            typ, msg_data = client.fetch(msg_id, '(RFC822 INTERNALDATE)')
            if typ != 'OK' or not msg_data:
                continue
            raw_email = None
            internal_date = None
            for part in msg_data:
                if isinstance(part, tuple):
                    # RFC822 payload
                    if b'RFC822' in part[0]:
                        raw_email = part[1]
                    # INTERNALDATE is in server response; we skip exact parse and rely on SINCE
            if not raw_email:
                continue
            msg = email.message_from_bytes(raw_email)
            subject = msg.get('Subject', '')
            from_ = msg.get('From', '')
            date_hdr = msg.get('Date')
            posted_at = None
            try:
                posted_at = email.utils.parsedate_to_datetime(date_hdr)
                if posted_at.tzinfo is None:
                    posted_at = posted_at.replace(tzinfo=timezone.utc)
                else:
                    posted_at = posted_at.astimezone(timezone.utc)
            except Exception:
                posted_at = datetime.now(timezone.utc)
            if posted_at < cutoff:
                continue
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    ctype = part.get_content_type()
                    disp = part.get('Content-Disposition', '')
                    if ctype == 'text/plain' and 'attachment' not in (disp or '').lower():
                        try:
                            body += part.get_payload(decode=True).decode(part.get_content_charset() or 'utf-8', errors='ignore')
                        except Exception:
                            continue
            else:
                try:
                    body = msg.get_payload(decode=True).decode(msg.get_content_charset() or 'utf-8', errors='ignore')
                except Exception:
                    body = str(msg.get_payload())
            results.append({
                "title": subject,
                "url": None,
                "content": f"From: {from_}\n\n{body}",
                "posted_at": posted_at.isoformat(),
            })
        return results
    finally:
        try:
            client.close()
        except Exception:
            pass
        client.logout()
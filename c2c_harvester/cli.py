import argparse
import os
from typing import List, Dict, Optional

from rich import print
from rich.table import Table
from rich.console import Console

from .config import load_config
from .storage import init_db, upsert_job, query_recent, export_rows
from .extract import extract_emails, extract_phones, extract_rate_range, classify_role, detect_visa_pref
from .sources.rss import fetch_recent_rss
from .sources.google_groups import fetch_recent_google_group
from .sources.imap_source import fetch_recent_imap

console = Console()


def cmd_init_db(args: argparse.Namespace) -> None:
    init_db(args.db)
    console.print("[green]Initialized database[/green]", justify="left")


def harvest_from_sources(cfg: Dict, since_hours: int) -> List[Dict]:
    roles_cfg = cfg.get("roles", {})
    all_items: List[Dict] = []

    for rss in (cfg.get("sources", {}).get("rss", []) or []):
        if not rss.get("enabled", False):
            continue
        try:
            items = fetch_recent_rss(rss.get("url"), since_hours)
            for it in items:
                content = it.get("content") or ""
                emails = extract_emails(content)
                phones = extract_phones(content)
                low, high = extract_rate_range(content)
                role = classify_role(f"{it.get('title','')}\n{content}", roles_cfg)
                visa = detect_visa_pref(content)
                all_items.append({
                    "source": "rss",
                    "url": it.get("url"),
                    "title": it.get("title"),
                    "content": content,
                    "posted_at": it.get("posted_at"),
                    "recruiter_email": emails[0] if emails else None,
                    "recruiter_phone": phones[0] if phones else None,
                    "role_category": role,
                    "rate_min": low,
                    "rate_max": high,
                    "visa_pref": visa,
                })
        except Exception as e:
            console.print(f"[yellow]RSS error: {e}[/yellow]")

    for gg in (cfg.get("sources", {}).get("google_groups", []) or []):
        if not gg.get("enabled", False):
            continue
        try:
            items = fetch_recent_google_group(gg.get("url"), since_hours)
            for it in items:
                content = it.get("content") or ""
                emails = extract_emails(content)
                phones = extract_phones(content)
                low, high = extract_rate_range(content)
                role = classify_role(f"{it.get('title','')}\n{content}", roles_cfg)
                visa = detect_visa_pref(content)
                all_items.append({
                    "source": "google_groups",
                    "url": it.get("url"),
                    "title": it.get("title"),
                    "content": content,
                    "posted_at": it.get("posted_at"),
                    "recruiter_email": emails[0] if emails else None,
                    "recruiter_phone": phones[0] if phones else None,
                    "role_category": role,
                    "rate_min": low,
                    "rate_max": high,
                    "visa_pref": visa,
                })
        except Exception as e:
            console.print(f"[yellow]Google Groups error: {e}[/yellow]")

    imap_cfg = cfg.get("sources", {}).get("imap")
    if imap_cfg:
        try:
            items = fetch_recent_imap(
                host=imap_cfg.get("host"),
                port=int(imap_cfg.get("port", 993)),
                ssl=bool(imap_cfg.get("ssl", True)),
                mailbox=imap_cfg.get("mailbox", "INBOX"),
                since_hours=since_hours,
                username_env=imap_cfg.get("username_env", "IMAP_USERNAME"),
                password_env=imap_cfg.get("password_env", "IMAP_PASSWORD"),
            )
            for it in items:
                content = it.get("content") or ""
                emails = extract_emails(content)
                phones = extract_phones(content)
                low, high = extract_rate_range(content)
                role = classify_role(f"{it.get('title','')}\n{content}", roles_cfg)
                visa = detect_visa_pref(content)
                all_items.append({
                    "source": "imap",
                    "url": it.get("url"),
                    "title": it.get("title"),
                    "content": content,
                    "posted_at": it.get("posted_at"),
                    "recruiter_email": emails[0] if emails else None,
                    "recruiter_phone": phones[0] if phones else None,
                    "role_category": role,
                    "rate_min": low,
                    "rate_max": high,
                    "visa_pref": visa,
                })
        except Exception as e:
            console.print(f"[yellow]IMAP error: {e}[/yellow]")

    return all_items


def cmd_harvest(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    items = harvest_from_sources(cfg, since_hours=args.since_hours)
    inserted = 0
    for job in items:
        if upsert_job(job, args.db):
            inserted += 1
    console.print(f"[green]Harvest complete[/green]: {inserted} new / {len(items)} total processed")


def cmd_export(args: argparse.Namespace) -> None:
    rows = query_recent(args.since_hours, args.db)
    export_rows(rows, args.format, args.out)
    console.print(f"[green]Exported[/green] {len(rows)} rows to {args.out}")


def cmd_outreach(args: argparse.Namespace) -> None:
    import smtplib
    from email.message import EmailMessage

    rows = query_recent(args.since_hours, args.db)
    target_rows = []
    for r in rows:
        if not r["recruiter_email"]:
            continue
        if args.visa:
            # enforce min-rate by visa
            low = r["rate_min"] or 0
            if args.min_rate and low < args.min_rate:
                continue
        target_rows.append(r)

    if not os.path.exists(args.template_path):
        console.print(f"[red]Template not found: {args.template_path}[/red]")
        return
    with open(args.template_path, "r", encoding="utf-8") as f:
        template = f.read()

    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("SMTP_FROM")
    if not all([host, port, username, password, sender]):
        console.print("[red]SMTP environment variables are not fully set[/red]")
        return

    sent = 0
    with smtplib.SMTP(host, port) as s:
        s.starttls()
        s.login(username, password)
        for r in target_rows:
            msg = EmailMessage()
            msg["From"] = sender
            msg["To"] = r["recruiter_email"]
            msg["Subject"] = args.subject
            body = template.format(
                role=r["role_category"] or "your open role",
                rate_min=r["rate_min"] or "",
                rate_max=r["rate_max"] or "",
                visa=args.visa or "",
                title=r["title"] or "",
            )
            msg.set_content(body)
            try:
                s.send_message(msg)
                sent += 1
            except Exception as e:
                console.print(f"[yellow]Failed to send to {r['recruiter_email']}: {e}[/yellow]")
    console.print(f"[green]Outreach sent[/green]: {sent} emails")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="c2c_harvester")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--db", default="c2c_jobs.db")

    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("init-db")
    s1.set_defaults(func=cmd_init_db)

    s2 = sub.add_parser("harvest")
    s2.add_argument("--since-hours", type=int, default=24)
    s2.set_defaults(func=cmd_harvest)

    s3 = sub.add_parser("export")
    s3.add_argument("--since-hours", type=int, default=24)
    s3.add_argument("--format", choices=["csv", "json"], default="csv")
    s3.add_argument("--out", required=True)
    s3.set_defaults(func=cmd_export)

    s4 = sub.add_parser("outreach")
    s4.add_argument("--since-hours", type=int, default=24)
    s4.add_argument("--visa", choices=["OPT", "H1B"], required=True)
    s4.add_argument("--min-rate", type=float, required=True)
    s4.add_argument("--subject", required=True)
    s4.add_argument("--template-path", required=True)
    s4.set_defaults(func=cmd_outreach)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
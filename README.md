## C2C Job Harvester

A small Python CLI that gathers C2C job requirements posted in the last 24 hours (RSS feeds, Google Groups HTML pages, and IMAP email), extracts recruiter contact details (email/phone), normalizes rate info, stores everything in SQLite, and helps with export and outreach.

### Features
- **Harvest**: RSS, Google Groups, and IMAP
- **Extract**: recruiter email, phone, rates, and role categories (BA/PM/Python/Java/DS/AI/ML)
- **Store**: local SQLite with deduplication
- **Export**: CSV/JSON for rapid submission
- **Outreach**: SMTP with templates and min-rate filters per visa type (OPT/H1B)

### Quickstart

1) Python 3.10+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Copy example config and edit it:
```bash
cp config.example.yaml config.yaml
cp .env.example .env
```

- `config.yaml` holds source definitions and role filters
- `.env` stores secrets (IMAP/SMTP credentials)

3) Initialize the database and run harvest:
```bash
python -m c2c_harvester init-db
python -m c2c_harvester harvest --since-hours 24
```

4) Export recent items:
```bash
python -m c2c_harvester export --since-hours 24 --format csv --out jobs.csv
```

5) Outreach (SMTP):
```bash
python -m c2c_harvester outreach --since-hours 24 \
  --visa OPT --min-rate 50 \
  --subject "Strong OPT candidates available" \
  --template-path templates/opt_intro.txt
```

### Configuration

See `config.example.yaml` for source configuration. You can list multiple RSS feeds, Google Group pages, and IMAP folders/mailboxes. All secrets go into `.env`.

### Scheduling (cron)

Run every hour to always catch the last 24 hours:
```bash
# Edit with: crontab -e
0 * * * * cd /workspace && . .venv/bin/activate && python -m c2c_harvester harvest --since-hours 24 >> /workspace/harvest.log 2>&1
```

### Notes
- **Respect site terms**. Prefer RSS and email lists you are subscribed to.
- **Parsing free-text posts is best-effort**; review exports before submitting.

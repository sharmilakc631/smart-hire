import os
from typing import Any, Dict

import yaml
from dotenv import load_dotenv


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config and environment variables.

    The function loads .env automatically and returns a dictionary with keys:
    - roles: mapping of role name -> list of keywords
    - sources: { rss: [...], google_groups: [...], imap: {...} }
    - filters: { include: [...], exclude: [...] }
    """
    load_dotenv(override=False)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    # Ensure structure
    data.setdefault("roles", {})
    data.setdefault("sources", {})
    data.setdefault("filters", {})
    data["filters"].setdefault("include", [])
    data["filters"].setdefault("exclude", [])
    return data


def getenv_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value is not None else default
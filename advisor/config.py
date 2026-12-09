from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_API_URL = "https://mayano.top/sweepy"
DEFAULT_PROCESS_NAME = "UmamusumePrettyDerby.exe"
DEFAULT_MDB_PATH = os.path.expanduser("~/AppData/LocalLow/Cygames/Umamusume/master/master.mdb")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def validate_brain_url(api_url: str) -> str:
    cleaned = str(api_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("api_url is empty")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("api_url has whitespace or control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in ("https", "http"):
        raise ValueError("api_url must start with https:// or http://")
    if not parsed.hostname:
        raise ValueError("api_url must include a host")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("api_url port is not 1-65535") from None
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("api_url port is not 1-65535")
    if parsed.username or parsed.password:
        raise ValueError("api_url has embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("api_url has a query or fragment")
    if parsed.scheme == "http" and parsed.hostname.casefold() not in _LOOPBACK_HOSTS:
        raise ValueError("http api_url is only allowed for loopback servers; use https otherwise")
    return cleaned


class AdvisorConfig:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path).resolve() if path is not None else DEFAULT_CONFIG_PATH
        self.data: dict[str, Any] = self._load()

    def _defaults(self) -> dict[str, Any]:
        return {
            "api_url": (os.environ.get("SWEEPY_API_URL") or DEFAULT_API_URL).strip().rstrip("/"),
            "api_key": (os.environ.get("SWEEPY_API_KEY") or "").strip(),
            "account_salt": secrets.token_hex(32),
            "process_name": DEFAULT_PROCESS_NAME,
            "mdb_path": DEFAULT_MDB_PATH,
            "burn_clocks": False,
            "advise_skills": False,
            "auto_ask": True,
            "always_on_top": True,
            "opacity": 0.96,
            "mode": "scoremaxxer",
        }

    def _load(self) -> dict[str, Any]:
        defaults = self._defaults()
        if not self.path.is_file():
            self._save_dict(defaults)
            return defaults
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return defaults
        if not isinstance(raw, dict):
            return defaults
        merged = dict(defaults)
        merged.update(raw)
        if not str(merged.get("account_salt") or "").strip() or len(str(merged["account_salt"])) < 32:
            merged["account_salt"] = secrets.token_hex(32)
            self._save_dict(merged)
        env_url = (os.environ.get("SWEEPY_API_URL") or "").strip().rstrip("/")
        env_key = (os.environ.get("SWEEPY_API_KEY") or "").strip()
        if env_url:
            merged["api_url"] = env_url
        if env_key and not str(merged.get("api_key") or "").strip():
            merged["api_key"] = env_key
        try:
            merged["api_url"] = validate_brain_url(merged.get("api_url") or DEFAULT_API_URL)
        except ValueError:
            merged["api_url"] = DEFAULT_API_URL
        merged["api_key"] = str(merged.get("api_key") or "").strip()
        merged["burn_clocks"] = bool(merged.get("burn_clocks", False))
        merged["advise_skills"] = bool(merged.get("advise_skills", False))
        merged["auto_ask"] = bool(merged.get("auto_ask", True))
        merged["always_on_top"] = bool(merged.get("always_on_top", True))
        try:
            merged["opacity"] = max(0.35, min(1.0, float(merged.get("opacity", 0.96))))
        except (TypeError, ValueError):
            merged["opacity"] = 0.96
        merged["process_name"] = str(merged.get("process_name") or DEFAULT_PROCESS_NAME).strip() or DEFAULT_PROCESS_NAME
        merged["mdb_path"] = str(merged.get("mdb_path") or DEFAULT_MDB_PATH)
        merged["mode"] = str(merged.get("mode") or "scoremaxxer").strip() or "scoremaxxer"
        return merged

    def _save_dict(self, payload: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError:
            pass

    def save(self) -> None:
        self._save_dict(self.data)

    def update(self, **kwargs: Any) -> dict[str, Any]:
        if "api_url" in kwargs and kwargs["api_url"] is not None:
            kwargs["api_url"] = validate_brain_url(str(kwargs["api_url"]))
        if "api_key" in kwargs and kwargs["api_key"] is not None:
            kwargs["api_key"] = str(kwargs["api_key"]).strip()
        self.data.update(kwargs)
        self.save()
        return dict(self.data)

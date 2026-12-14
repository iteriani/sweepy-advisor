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

DEFAULT_MODEL_MODE = "scoremaxxer"
MODEL_MODES: tuple[str, ...] = ("scoremaxxer", "parent_farmer")
_MODEL_ALIASES: dict[str, str] = {
    "scoremaxxer": "scoremaxxer",
    "score": "scoremaxxer",
    "scoremax": "scoremaxxer",
    "parent_farmer": "parent_farmer",
    "parent-farmer": "parent_farmer",
    "parent": "parent_farmer",
    "parents": "parent_farmer",
}

PARENT_FILTER_ROW_WIDTHS: tuple[int, ...] = (14, 4, 2, 4, 2, 4, 4, 4, 2)
PARENT_FILTER_FULL_MASKS: tuple[int, ...] = tuple((1 << w) - 1 for w in PARENT_FILTER_ROW_WIDTHS)
PARENT_SCHEDULE_TURN_MIN = 13
PARENT_SCHEDULE_TURN_MAX = 72

DEFAULT_PARENT_CONFIG: dict[str, Any] = {
    "filter_masks": list(PARENT_FILTER_FULL_MASKS),
    "race_schedule": {},
    "schedule_preset": "none",
    "filter_preset": "all",
}


def normalize_model_mode(raw: Any, default: str = DEFAULT_MODEL_MODE) -> str:
    if raw is None or isinstance(raw, bool):
        return default
    key = str(raw).strip().lower()
    if not key:
        return default
    return _MODEL_ALIASES.get(key, default)


def normalize_parent_config(
    raw: Any,
    *,
    valid_turn_programs: dict[int, set[int]] | None = None,
) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    raw_masks = src.get("filter_masks")
    filter_masks: list[int] = list(PARENT_FILTER_FULL_MASKS)
    if isinstance(raw_masks, (list, tuple)):
        for r_idx, width in enumerate(PARENT_FILTER_ROW_WIDTHS):
            if r_idx >= len(raw_masks):
                break
            full = (1 << width) - 1
            val = raw_masks[r_idx]
            if isinstance(val, bool) or val is None:
                continue
            try:
                iv = int(val)
            except (TypeError, ValueError):
                continue
            masked = iv & full
            filter_masks[r_idx] = masked if masked > 0 else full

    raw_sched = src.get("race_schedule")
    race_schedule: dict[str, int] = {}
    if isinstance(raw_sched, dict):
        for raw_turn, raw_pid in raw_sched.items():
            if isinstance(raw_turn, bool) or isinstance(raw_pid, bool):
                continue
            try:
                turn = int(raw_turn)
                pid = int(raw_pid)
            except (TypeError, ValueError):
                continue
            if not (PARENT_SCHEDULE_TURN_MIN <= turn <= PARENT_SCHEDULE_TURN_MAX) or pid <= 0:
                continue
            if valid_turn_programs is not None:
                allowed = valid_turn_programs.get(turn)
                if not allowed or pid not in allowed:
                    continue
            race_schedule[str(turn)] = pid
    elif isinstance(raw_sched, (list, tuple)) and len(raw_sched) >= PARENT_SCHEDULE_TURN_MAX + 1:
        for turn in range(PARENT_SCHEDULE_TURN_MIN, PARENT_SCHEDULE_TURN_MAX + 1):
            raw_pid = raw_sched[turn]
            if isinstance(raw_pid, bool) or raw_pid is None:
                continue
            try:
                pid = int(raw_pid)
            except (TypeError, ValueError):
                continue
            if pid <= 0:
                continue
            if valid_turn_programs is not None:
                allowed = valid_turn_programs.get(turn)
                if not allowed or pid not in allowed:
                    continue
            race_schedule[str(turn)] = pid

    ordered_schedule = {str(t): race_schedule[str(t)] for t in sorted(int(k) for k in race_schedule)}
    raw_sp = str(src.get("schedule_preset") or ("none" if not ordered_schedule else "custom")).strip() or "custom"
    if not ordered_schedule and raw_sp == "custom":
        raw_sp = "none"
    all_full = all(filter_masks[i] == PARENT_FILTER_FULL_MASKS[i] for i in range(len(PARENT_FILTER_ROW_WIDTHS)))
    raw_fp = str(src.get("filter_preset") or ("all" if all_full else "custom")).strip() or "custom"
    if all_full and raw_fp == "custom":
        raw_fp = "all"

    return {
        "filter_masks": filter_masks,
        "race_schedule": ordered_schedule,
        "schedule_preset": raw_sp,
        "filter_preset": raw_fp,
    }


def build_parent_brain_options(
    raw: Any,
    *,
    valid_turn_programs: dict[int, set[int]] | None = None,
) -> dict[str, Any]:
    cfg = normalize_parent_config(raw, valid_turn_programs=valid_turn_programs)
    sched_pids79 = [0] * 79
    for turn_str, pid in cfg["race_schedule"].items():
        turn = int(turn_str)
        if PARENT_SCHEDULE_TURN_MIN <= turn <= PARENT_SCHEDULE_TURN_MAX:
            sched_pids79[turn] = int(pid)
    return {
        "parent_mode": True,
        "parent_filter_masks": list(cfg["filter_masks"]),
        "parent_race_schedule": dict(cfg["race_schedule"]),
        "parent_sched_pids79": sched_pids79,
    }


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
            "autoplay_dry_run": False,
            "autoplay_delay": 0.55,
            "record_screens": True,
            "second_brain_mode": "agy",
            "second_brain_model": "gemini-4-hydrogen-low",
            "gemini_api_key": (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip(),
            "always_on_top": True,
            "opacity": 0.96,
            "mode": DEFAULT_MODEL_MODE,
            "parent_config": normalize_parent_config(DEFAULT_PARENT_CONFIG),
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
        merged["autoplay_dry_run"] = bool(merged.get("autoplay_dry_run", False))
        merged["record_screens"] = bool(merged.get("record_screens", True))
        sb_mode = str(merged.get("second_brain_mode") or "agy").strip().lower()
        merged["second_brain_mode"] = sb_mode if sb_mode in ("agy", "agy_smart", "gemini", "rules", "off") else "agy"
        merged["second_brain_model"] = str(merged.get("second_brain_model") or "gemini-4-hydrogen-low").strip() or "gemini-4-hydrogen-low"
        env_gkey = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        merged["gemini_api_key"] = str(merged.get("gemini_api_key") or env_gkey).strip()
        try:
            merged["autoplay_delay"] = max(0.2, min(5.0, float(merged.get("autoplay_delay", 0.55))))
        except (TypeError, ValueError):
            merged["autoplay_delay"] = 0.55
        merged["always_on_top"] = bool(merged.get("always_on_top", True))
        try:
            merged["opacity"] = max(0.35, min(1.0, float(merged.get("opacity", 0.96))))
        except (TypeError, ValueError):
            merged["opacity"] = 0.96
        merged["process_name"] = str(merged.get("process_name") or DEFAULT_PROCESS_NAME).strip() or DEFAULT_PROCESS_NAME
        merged["mdb_path"] = str(merged.get("mdb_path") or DEFAULT_MDB_PATH)
        merged["mode"] = normalize_model_mode(merged.get("mode"), DEFAULT_MODEL_MODE)
        merged["parent_config"] = normalize_parent_config(merged.get("parent_config"))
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
        if "mode" in kwargs and kwargs["mode"] is not None:
            kwargs["mode"] = normalize_model_mode(kwargs["mode"], DEFAULT_MODEL_MODE)
        if "parent_config" in kwargs and kwargs["parent_config"] is not None:
            kwargs["parent_config"] = normalize_parent_config(kwargs["parent_config"])
        self.data.update(kwargs)
        self.save()
        return dict(self.data)

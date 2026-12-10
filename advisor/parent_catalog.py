from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from advisor.config import DATA_DIR


class ParentCatalog:
    """Loads upstream Sweepy Parent Farmer metadata (presets, filter rows, valid turn races)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else (DATA_DIR / "parent_races.json")
        self.raw: dict[str, Any] = self._load()
        self.filter_rows: list[dict[str, Any]] = [
            dict(r) for r in (self.raw.get("filter_rows") or []) if isinstance(r, dict)
        ]
        self.schedule_presets: list[dict[str, Any]] = [
            dict(p) for p in (self.raw.get("schedule_presets") or []) if isinstance(p, dict)
        ]
        self.turns: list[dict[str, Any]] = [
            dict(t) for t in (self.raw.get("turns") or []) if isinstance(t, dict)
        ]
        self.valid_turn_programs: dict[int, set[int]] = {}
        for t_row in self.turns:
            try:
                t_val = int(t_row.get("turn") or 0)
            except (TypeError, ValueError):
                continue
            if t_val <= 0:
                continue
            pids: set[int] = set()
            for r_row in t_row.get("races") or []:
                if isinstance(r_row, dict):
                    try:
                        pid = int(r_row.get("program_id") or 0)
                    except (TypeError, ValueError):
                        continue
                    if pid > 0:
                        pids.add(pid)
            if pids:
                self.valid_turn_programs[t_val] = pids

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def preset_by_slug(self, slug: str) -> dict[str, Any] | None:
        key = str(slug or "").strip().lower()
        for preset in self.schedule_presets:
            if str(preset.get("slug") or "").strip().lower() == key:
                return preset
        return None

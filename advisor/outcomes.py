from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from advisor.config import DATA_DIR
from advisor.mdb import MasterDB

IGNORE_KEYS = frozenset({
    "single_mode_chara_id",
    "card_id",
    "chara_grade",
    "race_program_id",
    "reserve_race_program_id",
    "turn",
    "start_time",
    "succession_trained_chara_id_1",
    "succession_trained_chara_id_2",
})

# High-frequency generic / multi-trainee / random-stat events whose empirical diffs
# get poisoned when Dumper's outcomes.json unions stats across different trainings,
# races, RNG rolls, or trainees.
_CURATED_EVENT_CARDS: dict[str, dict[int, dict[str, str]]] = {
    "Extra Training": {
        0: {"energy": "Energy -5", "stats": "+5 to trained stat (1 stat only)", "hints": "", "conditions": ""},
        1: {"energy": "Energy +5", "stats": "", "hints": "", "conditions": ""},
    },
    "New Year's Resolutions": {
        0: {"energy": "", "stats": "+25 to 1 trainee stat (only +25)", "hints": "", "conditions": ""},
        1: {"energy": "Energy +20", "stats": "", "hints": "", "conditions": ""},
        2: {"energy": "", "stats": "SP +20", "hints": "", "conditions": ""},
    },
    "New Year's Shrine Visit": {
        0: {"energy": "Energy +30", "stats": "", "hints": "", "conditions": ""},
        1: {"energy": "", "stats": "All Stats +8 (+40 total)", "hints": "", "conditions": ""},
        2: {"energy": "", "stats": "SP +35", "hints": "", "conditions": ""},
    },
    "A Change of Pace with the Goddesses": {
        0: {"energy": "", "stats": "+1 RED Fragment (Darley), SP +4~9 (0 frags if 8/8 or Burst active)", "hints": "", "conditions": "+[Pure Passion]"},
        1: {"energy": "", "stats": "+1 BLUE Fragment (Godolphin), Spd +4 (0 frags if 8/8 or Burst active)", "hints": "", "conditions": "+[Pure Passion]"},
        2: {"energy": "", "stats": "+1 YELLOW Fragment (Byerley), Sta +4 (0 frags if 8/8 or Burst active)", "hints": "", "conditions": "+[Pure Passion]"},
    },
    "Dance Lesson": {
        0: {"energy": "", "stats": "+10 to 1 trainee stat (option A)", "hints": "", "conditions": ""},
        1: {"energy": "", "stats": "+10 to 1 trainee stat (option B)", "hints": "", "conditions": ""},
    },
    "At Summer Camp (Year 2)": {
        0: {"energy": "", "stats": "+10 to 1 trainee stat (option A)", "hints": "", "conditions": ""},
        1: {"energy": "", "stats": "+10 to 1 trainee stat (option B)", "hints": "", "conditions": ""},
    },
    "Victory!": {
        0: {"energy": "Energy -15", "stats": "Race rewards (1 random stat + SP)", "hints": "", "conditions": ""},
        1: {"energy": "Energy -5 or -20 (RNG)", "stats": "Race rewards (1 random stat + SP)", "hints": "", "conditions": ""},
    },
    "Solid Showing": {
        0: {"energy": "Energy -15", "stats": "Race rewards (1 random stat + SP)", "hints": "", "conditions": ""},
        1: {"energy": "Energy -5 or -20 (RNG)", "stats": "Race rewards (1 random stat + SP)", "hints": "", "conditions": ""},
    },
    "Defeat": {
        0: {"energy": "Energy -25", "stats": "Race rewards (small stat + SP)", "hints": "", "conditions": ""},
        1: {"energy": "Energy -15 or -35 (RNG)", "stats": "Race rewards (small stat + SP)", "hints": "", "conditions": ""},
    },
    "Get Well Soon!": {
        0: {"energy": "", "stats": "-5 failed stat, Mood -1 (safe)", "hints": "", "conditions": ""},
        1: {"energy": "", "stats": "-10 failed stat + Practice Poor OR heal (RNG)", "hints": "", "conditions": ""},
    },
    "Don't Overdo It!": {
        0: {"energy": "Energy +10", "stats": "-10 failed stat, Mood -1 (safe)", "hints": "", "conditions": ""},
        1: {"energy": "", "stats": "-20 failed stat, Mood -2 + Practice Poor OR heal (RNG)", "hints": "", "conditions": ""},
    },
    "Mystery Fortune Ritual!": {
        0: {"energy": "", "stats": "All Stats +7 (+35 total)", "hints": "", "conditions": ""},
        1: {"energy": "Energy +5", "stats": "", "hints": "", "conditions": ""},
    },
    "White Temptation": {
        0: {"energy": "Energy +10", "stats": "SP +5 (safe)", "hints": "", "conditions": ""},
        1: {"energy": "Energy +30", "stats": "SP +10 (risk: Slow Metabolism)", "hints": "", "conditions": ""},
    },
    "Fortune Favors the Friends!": {
        0: {"energy": "", "stats": "1 random stat +5~+8 (NOT all stats)", "hints": "", "conditions": ""},
        1: {"energy": "Energy +10", "stats": "", "hints": "", "conditions": ""},
    },
}

_SKIP_MERGE_EVENTS = frozenset(_CURATED_EVENT_CARDS.keys())
_FIVE_STATS = frozenset({"speed", "stamina", "power", "guts", "wiz"})


class OutcomeTracker:
    """Port of SweepTosher/dumper's live event outcome predictor & self-updating outcomes.json."""

    def __init__(self, mdb: MasterDB, path: Path | str | None = None) -> None:
        self.mdb = mdb
        self.path = Path(path) if path is not None else (DATA_DIR / "outcomes.json")
        self.db: dict[str, Any] = self._load()
        self.event_name: str | None = None
        self.story_id: int | None = None
        self.choice_map: dict[int, Any] = {}
        self.chara_info_before: dict[str, Any] | None = None
        self.pending_choice_slot: int | None = None
        self.pending_select_index: Any = None

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.db, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def calculate_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        diff: dict[str, Any] = {}
        for k, v_before in before.items():
            if k in IGNORE_KEYS:
                continue
            if isinstance(v_before, int) and not isinstance(v_before, bool):
                v_after = after.get(k)
                if isinstance(v_after, int) and not isinstance(v_after, bool) and v_after != v_before:
                    diff[k] = v_after - v_before

        eff_before = set(before.get("chara_effect_id_array") or [])
        eff_after = set(after.get("chara_effect_id_array") or [])
        gained = list(eff_after - eff_before)
        lost = list(eff_before - eff_after)
        if gained:
            diff["gained_conditions"] = gained
        if lost:
            diff["lost_conditions"] = lost

        tips_before = {
            tip["group_id"]: tip.get("level", 1)
            for tip in (before.get("skill_tips_array") or [])
            if isinstance(tip, dict) and "group_id" in tip
        }
        tips_after = {
            tip["group_id"]: tip.get("level", 1)
            for tip in (after.get("skill_tips_array") or [])
            if isinstance(tip, dict) and "group_id" in tip
        }
        gained_tips: dict[str, int] = {}
        for sid, after_lvl in tips_after.items():
            before_lvl = tips_before.get(sid, 0)
            if after_lvl > before_lvl:
                gained_tips[str(sid)] = after_lvl - before_lvl
        if gained_tips:
            diff["gained_skill_hints"] = gained_tips
        return diff

    @staticmethod
    def merge_diffs(existing: dict[str, Any], new_diff: dict[str, Any]) -> dict[str, Any]:
        """
        Merge a newly observed event diff without union-poisoning mutually exclusive
        single-stat RNG outcomes into fake all-stat rewards.
        """
        if not existing:
            return dict(new_diff)
        old_stats = {k for k in _FIVE_STATS if isinstance(existing.get(k), int) and existing[k] != 0}
        new_stats = {k for k in _FIVE_STATS if isinstance(new_diff.get(k), int) and new_diff[k] != 0}
        if (old_stats and new_stats and old_stats != new_stats) or existing.get("_random_stat"):
            # Two observations of the same choice hit DIFFERENT stat keys -> random stat reward!
            vals = [abs(int(existing[k])) for k in old_stats] + [abs(int(new_diff[k])) for k in new_stats]
            if isinstance(existing.get("_random_stat"), int):
                vals.append(abs(int(existing["_random_stat"])))
            merged = {k: v for k, v in existing.items() if k not in _FIVE_STATS}
            for k, v in new_diff.items():
                if k not in _FIVE_STATS:
                    merged[k] = v
            merged["_random_stat"] = max(vals) if vals else 5
            return merged

        merged = dict(existing)
        for k, new_val in new_diff.items():
            if k in ("gained_conditions", "lost_conditions"):
                merged[k] = list(set(merged.get(k, []) + new_val))
            elif k == "gained_skill_hints":
                hints = dict(merged.get(k, {}))
                for sid, lvl in new_val.items():
                    if sid not in hints or lvl > hints[sid]:
                        hints[sid] = lvl
                merged[k] = hints
            elif isinstance(new_val, int):
                merged[k] = new_val
        return merged

    def on_choice_request(self, raw_choice: int) -> None:
        if not self.event_name:
            return
        ui_slot = 0 if len(self.choice_map) <= 1 else int(raw_choice) - 1
        if ui_slot in self.choice_map:
            self.pending_choice_slot = ui_slot
            self.pending_select_index = self.choice_map[ui_slot]

    def on_response_events(
        self,
        chara_info: dict[str, Any] | None,
        unchecked_events: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        # Commit outcome diff from the choice just resolved
        if self.pending_select_index is not None and self.pending_choice_slot is not None:
            if isinstance(chara_info, dict) and isinstance(self.chara_info_before, dict) and len(self.choice_map) > 1:
                ev_name = str(self.event_name or "")
                if ev_name and ev_name not in _SKIP_MERGE_EVENTS:
                    diff = self.calculate_diff(self.chara_info_before, chara_info)
                    cnum_str = str(self.pending_choice_slot)
                    idx_str = str(self.pending_select_index)
                    # Key by story_id when available so distinct trainee events don't merge
                    store_key = f"story:{self.story_id}" if self.story_id else ev_name
                    self.db.setdefault(store_key, {}).setdefault(cnum_str, {})
                    existing = self.db[store_key][cnum_str].get(idx_str, {})
                    self.db[store_key][cnum_str][idx_str] = self.merge_diffs(existing, diff)
                    self._save()
            self.reset_pending()

        if not unchecked_events:
            return None

        ev = unchecked_events[0]
        if not isinstance(ev, dict):
            return None
        story_id = ev.get("story_id")
        sid_int = int(story_id) if isinstance(story_id, int) and not isinstance(story_id, bool) and story_id > 0 else None
        event_name = self.mdb.story_name(story_id)
        contents = ev.get("event_contents_info") if isinstance(ev.get("event_contents_info"), dict) else {}
        choices = contents.get("choice_array") or ev.get("choice_array") or []
        if not isinstance(choices, list):
            choices = []

        choice_map = {
            i: (c.get("select_index") if isinstance(c, dict) else i)
            for i, c in enumerate(choices)
        }
        self.event_name = event_name
        self.story_id = sid_int
        self.choice_map = choice_map
        self.chara_info_before = dict(chara_info) if isinstance(chara_info, dict) else None
        self.pending_choice_slot = None
        self.pending_select_index = None

        curated = _CURATED_EVENT_CARDS.get(event_name)
        story_entry = self.db.get(f"story:{sid_int}", {}) if sid_int else {}
        db_entry = story_entry or self.db.get(event_name, {})
        cards: list[dict[str, Any]] = []
        for ui_slot, select_index in choice_map.items():
            if curated is not None and ui_slot in curated:
                c = curated[ui_slot]
                cards.append({
                    "slot": ui_slot + 1,
                    "index": select_index,
                    "mapped": True,
                    "energy": c["energy"],
                    "stats": c["stats"],
                    "hints": c["hints"],
                    "conditions": c["conditions"],
                })
                continue
            diff = db_entry.get(str(ui_slot), {}).get(str(select_index))
            cards.append({
                "slot": ui_slot + 1,
                "index": select_index,
                "mapped": diff is not None,
                "energy": self.format_energy(diff),
                "stats": self.format_stats(diff),
                "hints": self.format_hints(diff),
                "conditions": self.format_conditions(diff),
            })
        return {
            "event_id": ev.get("event_id"),
            "story_id": story_id,
            "event_name": event_name,
            "choices": cards,
        }

    def reset_pending(self) -> None:
        self.event_name = None
        self.story_id = None
        self.choice_map = {}
        self.chara_info_before = None
        self.pending_choice_slot = None
        self.pending_select_index = None

    @staticmethod
    def format_energy(diff: dict[str, Any] | None) -> str:
        if not diff:
            return ""
        parts: list[str] = []
        if "vital" in diff:
            v = diff["vital"]
            parts.append(f"Energy {'+' if v > 0 else ''}{v}")
        if "max_vital" in diff:
            v = diff["max_vital"]
            parts.append(f"Max Energy {'+' if v > 0 else ''}{v}")
        return ", ".join(parts)

    @staticmethod
    def format_stats(diff: dict[str, Any] | None) -> str:
        if not diff:
            return ""
        mapping = (
            ("speed", "Spd"),
            ("stamina", "Sta"),
            ("power", "Pow"),
            ("guts", "Gut"),
            ("wiz", "Wit"),
            ("motivation", "Mood"),
            ("skill_point", "SP"),
        )
        parts: list[str] = []
        if isinstance(diff.get("_random_stat"), int) and diff["_random_stat"] != 0:
            v = diff["_random_stat"]
            parts.append(f"1 Random Stat {'+' if v > 0 else ''}{v}")
        for k, label in mapping:
            if k in diff:
                v = diff[k]
                parts.append(f"{label} {'+' if v > 0 else ''}{v}")
        return ", ".join(parts)

    def format_hints(self, diff: dict[str, Any] | None) -> str:
        if not diff or "gained_skill_hints" not in diff:
            return ""
        parts: list[str] = []
        for hid, lvl in diff["gained_skill_hints"].items():
            parts.append(f"{self.mdb.skill_group_name(hid)} (+{lvl})")
        return ", ".join(parts)

    def format_conditions(self, diff: dict[str, Any] | None) -> str:
        if not diff:
            return ""
        parts: list[str] = []
        for cid in diff.get("gained_conditions") or []:
            parts.append(f"+[{self.mdb.condition_name(cid)}]")
        for cid in diff.get("lost_conditions") or []:
            parts.append(f"-[{self.mdb.condition_name(cid)}]")
        return ", ".join(parts)

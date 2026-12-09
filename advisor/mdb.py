from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from advisor.config import DATA_DIR, DEFAULT_MDB_PATH

_RICH_TAG_RE = re.compile(r"</?(?:color|size|b|i|material|quad|n)(?:=[^>]*)?>", re.IGNORECASE)

_GRADE_LABELS: dict[int, str] = {
    100: "G1",
    200: "G2",
    300: "G3",
    400: "OP",
    700: "Pre-OP",
    800: "Maiden",
    900: "Debut",
    999: "EX",
}

_GROUND_LABELS: dict[int, str] = {
    1: "Turf",
    2: "Dirt",
}


def strip_rich_tags(text: str) -> str:
    cleaned = _RICH_TAG_RE.sub("", str(text or ""))
    return " ".join(cleaned.replace("\\n", " ").split())


class MasterDB:
    """Read-only lookup cache over Umamusume's master.mdb + bundled fallback JSON."""

    def __init__(self, mdb_path: str | Path | None = None) -> None:
        self.mdb_path = Path(os.path.expanduser(str(mdb_path or DEFAULT_MDB_PATH)))
        self.loaded = False

        self.stories: dict[int, str] = {}
        self.conditions: dict[int, str] = {}
        self.skills: dict[int, str] = {}
        self.skill_groups: dict[int, str] = {}
        self.cards: dict[int, str] = {}
        self.songs: dict[int, str] = {}
        self.squares: dict[int, dict[str, str]] = {}
        self.programs: dict[int, dict[str, Any]] = {}

        self._load_chara_fallback()
        self._load_mdb()

    def _load_chara_fallback(self) -> None:
        path = DATA_DIR / "chara_names.json"
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    try:
                        self.cards[int(k)] = str(v)
                    except (TypeError, ValueError):
                        continue
        except (OSError, json.JSONDecodeError):
            pass

    def _load_mdb(self) -> None:
        if not self.mdb_path.is_file():
            return
        try:
            conn = sqlite3.connect(f"file:{self.mdb_path}?mode=ro", uri=True)
        except sqlite3.Error:
            try:
                conn = sqlite3.connect(str(self.mdb_path))
            except sqlite3.Error:
                return
        try:
            cur = conn.cursor()

            # Events / stories (cat 181)
            for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=181'):
                self.stories[int(idx)] = strip_rich_tags(text)

            # Conditions (cat 142)
            for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=142'):
                self.conditions[int(idx)] = strip_rich_tags(text)

            # Card names (cat 4)
            for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=4'):
                self.cards[int(idx)] = strip_rich_tags(text)

            # Songs (cat 16)
            for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=16'):
                self.songs[int(idx)] = strip_rich_tags(text)

            # Skills (cat 47) & group -> name (matching dumper's preference)
            for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=47'):
                self.skills[int(idx)] = strip_rich_tags(text)

            group_to_names: dict[int, list[str]] = {}
            for sid, group_id in cur.execute("SELECT id, group_id FROM skill_data"):
                name = self.skills.get(int(sid))
                if name:
                    group_to_names.setdefault(int(group_id), []).append(name)
            for group_id, names in group_to_names.items():
                chosen = next((n for n in names if "○" in n), None)
                if not chosen:
                    chosen = next((n for n in names if "◎" not in n and "×" not in n), None)
                self.skill_groups[group_id] = chosen or names[0]

            # Grand Live squares & lessons (cat 209 = title, cat 207 = bonus effect)
            square_titles = {
                int(idx): strip_rich_tags(text)
                for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=209')
            }
            square_effects = {
                int(idx): strip_rich_tags(text)
                for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=207')
            }
            try:
                for sq_id, title_id, content_id, sq_type in cur.execute(
                    "SELECT id, square_title_text_id, square_content_text_id, square_type FROM single_mode_live_square"
                ):
                    self.squares[int(sq_id)] = {
                        "title": square_titles.get(int(title_id), f"Square {sq_id}"),
                        "effect": square_effects.get(int(content_id), ""),
                        "kind": "song" if int(sq_type) == 2 else "lesson",
                    }
            except sqlite3.Error:
                pass

            # Races: single_mode_program -> race_instance -> race -> race_course_set
            race_inst_names = {
                int(idx): strip_rich_tags(text)
                for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=28')
            }
            race_names = {
                int(idx): strip_rich_tags(text)
                for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=32')
            }
            track_names = {
                int(idx): strip_rich_tags(text)
                for idx, text in cur.execute('SELECT "index", text FROM text_data WHERE category=35')
            }
            courses: dict[int, tuple[str, int, str]] = {}
            try:
                for cid, tid, dist, ground in cur.execute(
                    "SELECT id, race_track_id, distance, ground FROM race_course_set"
                ):
                    courses[int(cid)] = (
                        track_names.get(int(tid), ""),
                        int(dist),
                        _GROUND_LABELS.get(int(ground), ""),
                    )
            except sqlite3.Error:
                pass

            races: dict[int, tuple[str, int]] = {}
            try:
                for rid, grade, course_set in cur.execute("SELECT id, grade, course_set FROM race"):
                    races[int(rid)] = (_GRADE_LABELS.get(int(grade), ""), int(course_set))
            except sqlite3.Error:
                pass

            race_instances: dict[int, int] = {}
            try:
                for riid, rid in cur.execute("SELECT id, race_id FROM race_instance"):
                    race_instances[int(riid)] = int(rid)
            except sqlite3.Error:
                pass

            try:
                for pid, riid in cur.execute("SELECT id, race_instance_id FROM single_mode_program"):
                    pid_i = int(pid)
                    riid_i = int(riid)
                    rid = race_instances.get(riid_i, 0)
                    name = race_inst_names.get(riid_i) or race_names.get(rid) or f"Race #{pid_i}"
                    grade, cset = races.get(rid, ("", 0))
                    track, dist, ground = courses.get(cset, ("", 0, ""))
                    self.programs[pid_i] = {
                        "program_id": pid_i,
                        "name": name,
                        "grade": grade,
                        "track": track,
                        "distance": dist,
                        "ground": ground,
                    }
            except sqlite3.Error:
                pass

            self.loaded = True
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def story_name(self, story_id: Any) -> str:
        try:
            sid = int(story_id)
        except (TypeError, ValueError):
            return f"Event {story_id}"
        return self.stories.get(sid, f"Event {sid}")

    def condition_name(self, cond_id: Any) -> str:
        try:
            cid = int(cond_id)
        except (TypeError, ValueError):
            return str(cond_id)
        return self.conditions.get(cid, str(cid))

    def skill_name(self, skill_id: Any) -> str:
        try:
            sid = int(skill_id)
        except (TypeError, ValueError):
            return f"Skill {skill_id}"
        return self.skills.get(sid, f"Skill #{sid}")

    def skill_group_name(self, group_id: Any) -> str:
        try:
            gid = int(group_id)
        except (TypeError, ValueError):
            return str(group_id)
        return self.skill_groups.get(gid, str(gid))

    def card_name(self, card_id: Any) -> str:
        try:
            cid = int(card_id)
        except (TypeError, ValueError):
            return "Unknown Trainee"
        return self.cards.get(cid, f"Trainee #{cid}")

    def square_info(self, square_id: Any) -> dict[str, str]:
        try:
            sid = int(square_id)
        except (TypeError, ValueError):
            return {"title": f"Square {square_id}", "effect": "", "kind": "lesson"}
        return self.squares.get(sid, {"title": f"Square #{sid}", "effect": "", "kind": "lesson"})

    def race_info(self, program_id: Any) -> dict[str, Any]:
        try:
            pid = int(program_id)
        except (TypeError, ValueError):
            return {"program_id": 0, "name": f"Race #{program_id}", "grade": "", "track": "", "distance": 0, "ground": ""}
        return self.programs.get(
            pid,
            {"program_id": pid, "name": f"Race #{pid}", "grade": "", "track": "", "distance": 0, "ground": ""},
        )

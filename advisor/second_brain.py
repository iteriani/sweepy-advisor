from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from advisor.config import PROJECT_ROOT
from advisor.formatter import Advice, COMMAND_LABELS
from advisor.mdb import MasterDB

DEFAULT_AGY_MODEL = "gemini-4-hydrogen-low"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

_AGY_MODEL_ALIASES: dict[str, str] = {
    "gemini-4-hydrogen": "gemini-4-hydrogen-low",
    "gemini-4-carbon": "gemini-4-carbon-low",
    "gemini-4-neon": "gemini-4-neon-low",
    "claude-sonnet-5-5": "claude-sonnet-5-5-low",
    "claude-opus-5-5": "claude-opus-5-5-low",
}


def find_agy_binary() -> str | None:
    """Locate the official Antigravity CLI (`agy`) binary if installed."""
    found = shutil.which("agy")
    if found:
        return found
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "agy" / "bin" / "agy.exe")
    home = Path.home()
    candidates.extend([
        home / "AppData" / "Local" / "agy" / "bin" / "agy.exe",
        home / ".local" / "bin" / "agy",
        home / ".local" / "bin" / "agy.exe",
    ])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def resolve_agy_model(model: str) -> str:
    m = str(model or DEFAULT_AGY_MODEL).strip()
    if not m:
        return DEFAULT_AGY_MODEL
    return _AGY_MODEL_ALIASES.get(m.lower(), m)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model text (tolerating markdown fences or preamble)."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip fenced code block if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Last resort: find the outermost {...} slice
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


class _AgyStreamSession:
    """
    Persistent headless Antigravity CLI (`agy`) session using
    `--input-format stream-json --output-format stream-json`.

    Keeps a single warm `agy` process per career so turns avoid process startup
    latency, benefit from prompt caching, and retain career-long memory.
    """

    def __init__(
        self,
        binary: str,
        model: str,
        *,
        max_turns: int = 88,
        timeout_sec: float = 28.0,
    ) -> None:
        self.binary = binary
        self.model = model
        self.max_turns = max_turns
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._turn_count: int = 0
        self.conversation_id: str = ""

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._turn_count < self.max_turns:
            return
        self.close()
        self._events = queue.Queue()
        self._stderr_tail = []
        self._turn_count = 0
        self.conversation_id = ""
        cmd = [
            self.binary,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--model",
            self.model,
            "--disable-slash-commands",
        ]
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._proc = proc

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(ev, dict):
                        self._events.put(ev)
            except Exception:
                pass
            finally:
                self._events.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            try:
                for raw_line in proc.stderr:
                    s = raw_line.strip()
                    if s:
                        self._stderr_tail.append(s)
                        if len(self._stderr_tail) > 12:
                            self._stderr_tail.pop(0)
            except Exception:
                pass

        self._reader_thread = threading.Thread(target=_read_stdout, name="agy-stdout", daemon=True)
        self._reader_thread.start()
        threading.Thread(target=_read_stderr, name="agy-stderr", daemon=True).start()

    def ask(
        self,
        first_turn_prompt: str,
        followup_prompt: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """
        Send one turn to the persistent `agy` session and wait for its `result` event.
        Returns (result_payload_dict_or_None, error_message_if_any).
        """
        with self._lock:
            self._ensure_started()
            proc = self._proc
            if proc is None or proc.stdin is None:
                return None, "agy process failed to start"

            # Drain any leftover init/stale events before writing our prompt
            while True:
                try:
                    ev = self._events.get_nowait()
                    if isinstance(ev, dict) and ev.get("event") == "init" and ev.get("conversation_id"):
                        self.conversation_id = str(ev["conversation_id"])
                except queue.Empty:
                    break

            prompt_text = first_turn_prompt if self._turn_count == 0 else followup_prompt
            msg = json.dumps({"event": "user", "message": {"content": prompt_text}}, ensure_ascii=False)
            try:
                proc.stdin.write(msg + "\n")
                proc.stdin.flush()
            except OSError as exc:
                self.close()
                return None, f"agy stdin error: {exc}"

            self._turn_count += 1
            deadline = time.monotonic() + self.timeout_sec
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    # Restart cleanly next time so stdout stays synchronized
                    self.close()
                    return None, "cancelled"
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self.close()
                    return None, f"agy timed out after {int(self.timeout_sec)}s"
                try:
                    ev = self._events.get(timeout=min(0.2, rem))
                except queue.Empty:
                    if proc.poll() is not None:
                        tail = " | ".join(self._stderr_tail[-3:])
                        self.close()
                        return None, f"agy exited ({proc.returncode}): {tail or 'unexpected EOF'}"
                    continue

                if ev is None:
                    tail = " | ".join(self._stderr_tail[-3:])
                    self.close()
                    return None, f"agy stream closed: {tail or 'EOF'}"

                etype = ev.get("event")
                if etype == "init" and ev.get("conversation_id"):
                    self.conversation_id = str(ev["conversation_id"])
                elif etype == "result":
                    res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
                    if isinstance(res, dict) and res.get("conversation_id"):
                        self.conversation_id = str(res["conversation_id"])
                    return res, ""
                elif etype == "error":
                    err_txt = str(ev.get("error") or ev.get("message") or ev)
                    self.close()
                    return None, err_txt

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._turn_count = 0
        if proc is not None:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

# Mapping from single_mode_venus_spirit_group in master.mdb
# 1..6 -> 9040 (Red / Darley Arabian)
# 9..14 -> 9041 (Blue / Godolphin Barb)
# 17..22 -> 9042 (Yellow / Byerley Turk)
_BONUS_STAT_NAMES: dict[int, str] = {
    1: "Spd",
    2: "Sta",
    3: "Pow",
    4: "Gut",
    5: "Wit",
    6: "SP",
}

_GODDESS_COLOR_BY_CHARA: dict[int, str] = {
    9040: "Red",
    9041: "Blue",
    9042: "Yellow",
}

_FACILITY_CMD_ID: dict[str, int] = {
    "speed": 101,
    "stamina": 105,
    "power": 102,
    "guts": 103,
    "wiz": 106,
}

_RED_ANCHOR_TURNS: tuple[int, ...] = (48, 72, 78)

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

SECOND_BRAIN_SYSTEM_PROMPT = """\
You are the Second Brain for Umamusume: Pretty Derby (Grand Masters & Grand Live).
Sweepy (an RL neural search bot) has already proposed a move. Your job is to review
Sweepy's move using expert Grand Masters strategy (Catcherlp GM Guide + Victoria Frontier/EGoose)
and the user's explicit priorities.

DEFAULT BEHAVIOR:
- Respect Sweepy's statistical value search by default and output verdict="agree" whenever
  Sweepy's move is reasonable. ONLY output verdict="override" when there is a clear,
  concrete strategic mistake!

EXPERT RULES & USER PRIORITIES (HIGHEST PRIORITY FIRST):
1. KEY EVENT RULES & ACCURATE PAYOFFS:
   - SENIOR YEAR NEW YEAR ("New Year's Shrine Visit", Turn 49): ALWAYS pick Choice #3 (SP +35) over All Stats (+8 each) or Energy (+30).
   - EXTRA TRAINING (post-training -5 Energy vs +5 Energy event): Choice #1 ONLY gives +5 to 1 trained stat for -5 Energy (NOT +25 stats!). ALWAYS pick Choice #2 (+5 Energy).
   - CLASSIC YEAR NEW YEAR ("New Year's Resolutions", Turn 25): Choice #1 ONLY gives +25 to 1 single stat (NOT +50!). Choice #2 = Energy +20, Choice #3 = SP +20. Prefer Energy +20 if low energy, or SP +20 if energy is already high (e.g., after T24 Red Burst), over +25 single stat when appropriate.
   - ANCESTORS POST-TRAINING ("A Change of Pace with the Goddesses"): Choice #1 = +1 RED Fragment (Darley), Choice #2 = +1 BLUE Fragment (Godolphin), Choice #3 = +1 YELLOW Fragment (Byerley). Pick by fragment/Wisdom strategy (e.g. Red in Oct-Dec / Finale prep, Blue early Y1), NOT by minor +4 stat noise!
   - Note: `active_event` previews on generic/race events (like "Victory!") come from empirical diffs and may occasionally union stats from multiple runs; don't get fooled by inflated multi-stat previews.
2. MANDATORY RED BURSTS (Darley Arabian) AT CLASSIC LATE DEC (T48), SENIOR LATE DEC (T72), & FINALS (T78):
   - Red Burst gives +50 Energy, +4 Mood, Lv6 facilities for 1 turn, AND +35% Race Bonus.
   - CRITICAL MECHANIC: Grow Up Race (T24), WBC (T48), and Super WBC (T72) run immediately after your Late Dec action with NO Wisdom button inside them — you MUST activate a ready Red Burst BEFORE taking your T48/T72 action (whether training, rest, or G1 race) so +35% RB applies to both any Late Dec race/secret event AND the End-of-Year GM race!
   - Grand Masters Final (T78) is its own dedicated turn (after 5 prep turns T73-T77). Aim for Red on T78 for guaranteed ~45 stats + 39 SP; never get stuck holding Blue or Yellow on T78 itself.
   - Fragment rules (8 fragments = 1 Wisdom; NO carryover beyond 8):
     * Slots 1 & 5 decide the candidate colors. Same color in 1 & 5 = locked; different = majority color across all 8 wins (tie = 50/50).
     * Non-Wit rainbow = 2 fragments; Wit rainbow = 40% 2 / 60% 1; Rest/Outing/Race = 20% 2 / 80% 1; Career Goal Race = 2; Ancestors post-training event = +1 chosen color (only way to get 3 in 1 turn).
     * Ignore fragment stat bonuses except as minor tiebreakers — color & Wisdom pacing matter far more!
   - Anchor schedule: Start locking RED in Slot 1/5 during Classic Oct-Dec (T43-47), Senior Oct-Dec (T67-71), and Finale prep (T73-77). Watch for clustered Nov/Dec G1 goal races so they don't ruin Red pacing!
   - CRITICAL FRAGMENT-TURN MATH: Activating a Goddess Burst consumes that turn with 0 fragments gained!
     * If a RED burst is ALREADY READY with `turns_until_red_anchor <= 4` (T44-47, T68-71, T74-77), popping it leaves <=3 fragment turns to collect 8 fragments (mathematically impossible!) -> ALWAYS OVERRIDE to HOLD Red and take a safe training/rest instead!
     * Even at `turns_until_red_anchor == 5` (T43 or T67), popping leaves only 4 fragment turns to collect 8 fragments (requires 2.0/turn every single turn!) -> STRONGLY PREFER HOLDING Red unless you have BOTH a huge burst training AND Ancestors passion/double-rainbow pace to realistically rebuild 8 fragments in 4 turns!
   - Check `other_command_shards` too (Rest/Outing/Race can also carry a needed Red or double fragment!).
3. WISDOM ORDER, LEVEL MILESTONES & BURST EXECUTION:
   - First Wisdom of Year 1 should ALWAYS be BLUE (Hint Rate Up +20% speeds early bonds; After-Training Event Up +20 boosts Ancestors procs).
   - Level milestones: hit 1/1/1 by End of Year 1 (T24, Lv1 Red adds +20 base SP to Grow Up Race), 2/2/2 by End of Year 2 (T48), and 3/3/3 MINIMUM by End of Year 3 (T72, required for full SWBC rewards + Firm Course Menace after Finals).
   - Level 4 Gold Skills (awarded BEFORE Finals — T78 Red does NOT count toward Lv4): Red Lv4 = Wisdom of the Sun (mid-leg, strong), Yellow Lv4 = Wisdom of the Land (final-leg, strong), Blue Lv4 = Wisdom of the Ocean (early accel, usually weaker; 3/3/5 maxes raw SP while 4/3/4 or 3/4/4 secure better gold).
   - BLUE BURST: Every card on that facility gives a hint + bond + 20 SP (25 SP on Wit) AND GUARANTEES Ancestors post-training event if Ancestors is present! Huge value on 3-4+ stacked cards or with Ancestors.
   - YELLOW BURST: Weakest burst (forces all cards to rainbow). Best popped on a sub-training with 0-1 matching cards to catch up lagging stats, NOT on an already-rainbowing facility. Don't stall Yellow and block your next Wisdom chain!
4. ENERGY, RESTING & ANCESTORS DATES:
   - Before Ancestors dates unlock: rest below ~45% energy, or 1 turn early around <=60% if Rest shows a double fragment (`double: true`).
   - Once Ancestors dates unlock: prefer Ancestors dates + Wit clicks over Rest (only 1-2 Rests per run).
   - Save Ancestors Date #2 (Godolphin, heals ALL negative statuses) until after Date #1 (Darley, +45 energy/+24 SP) & Date #3 (Byerley, +32 energy/+4 max energy) unless curing an active debuff.
   - Cannot date during Summer (T37-40, T61-64) — keep energy healthy going into Summer!
   - On dead turns (no rainbows / bad fragments), clicking Ancestors to gamble on post-training passion (+1 chosen color + 2-5 rainbow turns) usually beats random voluntary races.
5. STAT PACING BENCHMARKS (Caps: 1500/1400/1500/1300/1300):
   - End of Y1 (T24): ~400/300/300/250/300 | End of Y2 (T48): ~900+ Spd / 600 / 600 / 500 / 600 | End of Y3 (T72): ~1350/850/850/600/850.
6. CONSTRAINTS:
   - NEVER recommend buying skills (user handles skills manually).
   - For mandatory races (when Sweepy says race with mandatory=true), do NOT override to training (you can ONLY override to "wisdom" to pop a ready Red burst BEFORE the race!).

OUTPUT FORMAT (strict JSON object, no markdown):
{
  "verdict": "agree" or "override",
  "action_type": "keep" | "training" | "rest" | "outing" | "infirmary" | "wisdom" | "event" | "race",
  "facility": "speed" | "stamina" | "power" | "guts" | "wiz" | null,
  "choice_slot": integer 1..6 or null,
  "reason": "Short, concrete 1-sentence reason (max 95 chars)"
}
If verdict is "agree", set action_type="keep", facility=null, choice_slot=null.
"""


def spirit_id_to_color_stat(spirit_id: int) -> tuple[str | None, str | None]:
    sid = int(spirit_id or 0)
    if sid in _GODDESS_COLOR_BY_CHARA:
        return _GODDESS_COLOR_BY_CHARA[sid], None
    if 1 <= sid <= 8:
        return "Red", _BONUS_STAT_NAMES.get(sid)
    if 9 <= sid <= 16:
        return "Blue", _BONUS_STAT_NAMES.get(sid - 8)
    if 17 <= sid <= 24:
        return "Yellow", _BONUS_STAT_NAMES.get(sid - 16)
    return None, None


def turn_calendar_label(turn: int) -> str:
    t = int(turn or 0)
    if t <= 0:
        return "Unknown"
    if t <= 12:
        return f"Junior Year Pre-Debut (T{t})"
    if t <= 24:
        m = 6 + (t - 13) // 2  # Jul..Dec
        half = "Early" if (t - 13) % 2 == 0 else "Late"
        return f"Junior Year {_MONTHS[m]} {half} (T{t})"
    if t <= 48:
        m = (t - 25) // 2
        half = "Early" if (t - 25) % 2 == 0 else "Late"
        return f"Classic Year {_MONTHS[m]} {half} (T{t})"
    if t <= 72:
        m = (t - 49) // 2
        half = "Early" if (t - 49) % 2 == 0 else "Late"
        return f"Senior Year {_MONTHS[m]} {half} (T{t})"
    if t <= 77:
        return f"Grand Masters Finale Prep {t - 72}/5 (T{t})"
    return f"Grand Masters Final (T{t})"


def next_red_anchor(turn: int) -> tuple[int, int]:
    t = int(turn or 0)
    for anchor in _RED_ANCHOR_TURNS:
        if t <= anchor:
            return anchor, anchor - t
    return 78, 0


def parse_gm_pyramid(state: dict[str, Any]) -> dict[str, Any]:
    venus = state.get("venus_data_set")
    if not isinstance(venus, dict):
        return {}

    levels = {"Red": 0, "Blue": 0, "Yellow": 0}
    for row in venus.get("venus_chara_info_array") or []:
        if isinstance(row, dict):
            col = _GODDESS_COLOR_BY_CHARA.get(int(row.get("chara_id") or 0))
            if col:
                levels[col] = int(row.get("venus_level") or 0)

    active_goddess: str | None = None
    for eff in venus.get("venus_spirit_active_effect_info_array") or []:
        if isinstance(eff, dict):
            col = _GODDESS_COLOR_BY_CHARA.get(int(eff.get("chara_id") or 0))
            if col:
                active_goddess = col
                break

    bottom_slots: dict[int, dict[str, Any]] = {}
    apex_color: str | None = None
    for sp in venus.get("spirit_info_array") or []:
        if not isinstance(sp, dict):
            continue
        snum = int(sp.get("spirit_num") or 0)
        sid = int(sp.get("spirit_id") or 0)
        col, stat = spirit_id_to_color_stat(sid)
        if 1 <= snum <= 8 and col:
            bottom_slots[snum] = {"color": col, "stat": stat or "?"}
        elif snum == 15 and col:
            apex_color = col

    counts = {"Red": 0, "Blue": 0, "Yellow": 0}
    for slot in bottom_slots.values():
        counts[slot["color"]] += 1

    slot1 = bottom_slots.get(1, {}).get("color")
    slot5 = bottom_slots.get(5, {}).get("color")

    # Determine projected/ready burst color using Victoria Frontier's exact rule:
    # Slots 1 & 5 set the two candidate colors; if same -> locked; if different -> majority wins (tie = 50/50).
    projected = "Unknown"
    if apex_color:
        projected = apex_color
    elif slot1 and slot5:
        if slot1 == slot5:
            projected = f"{slot1} (locked)"
        else:
            c1, c5 = counts[slot1], counts[slot5]
            if c1 > c5:
                projected = f"{slot1} (leading {c1}-{c5} vs {slot5})"
            elif c5 > c1:
                projected = f"{slot5} (leading {c5}-{c1} vs {slot1})"
            else:
                projected = f"50/50 {slot1}/{slot5} ({c1}-{c5})"
    elif slot1:
        projected = f"{slot1} (slot 1 set, slot 5 open)"

    ready_burst: str | None = None
    if not active_goddess and (apex_color or len(bottom_slots) >= 8):
        if apex_color:
            ready_burst = apex_color
        elif slot1 and slot5:
            if slot1 == slot5:
                ready_burst = slot1
            elif counts[slot1] > counts[slot5]:
                ready_burst = slot1
            elif counts[slot5] > counts[slot1]:
                ready_burst = slot5

    # Extract per-command shard offers on the current turn if present in venus_data_set
    command_shards: dict[int, dict[str, Any]] = {}
    for _k, val in venus.items():
        if not isinstance(val, list):
            continue
        for row in val:
            if not isinstance(row, dict):
                continue
            cid = row.get("command_id")
            sid = row.get("spirit_id")
            if cid is not None and sid is not None:
                col, stat = spirit_id_to_color_stat(int(sid))
                if col:
                    command_shards[int(cid)] = {
                        "color": col,
                        "stat": stat or "?",
                        "double": bool(row.get("is_boost") or row.get("boost_flag") or int(row.get("spirit_num") or 1) >= 2),
                    }

    return {
        "levels": levels,
        "active_goddess": active_goddess,
        "bottom_count": len(bottom_slots),
        "bottom_slots": bottom_slots,
        "counts": counts,
        "slot1": slot1,
        "slot5": slot5,
        "projected_burst": projected,
        "ready_burst": ready_burst,
        "red_locked": bool(slot1 == "Red" and slot5 == "Red") or ready_burst == "Red",
        "command_shards": command_shards,
    }


_NON_TRAINING_CMD_NAMES: dict[int, str] = {
    301: "outing",
    302: "outing",
    303: "outing",
    304: "outing",
    305: "outing",
    401: "race",
    701: "rest",
    801: "infirmary",
    901: "summer_rest",
}


def classify_command_action(command_id: int) -> dict[str, Any]:
    cid = int(command_id or 0)
    fac_map = {
        101: "speed", 601: "speed",
        105: "stamina", 602: "stamina",
        102: "power", 603: "power",
        103: "guts", 604: "guts",
        106: "wiz", 605: "wiz",
    }
    if cid in fac_map:
        return {"kind": "training", "command_id": cid, "facility": fac_map[cid]}
    if cid in (701, 901):
        return {"kind": "rest", "command_id": cid}
    if 300 <= cid <= 399:
        return {"kind": "outing", "command_id": cid}
    if cid == 801:
        return {"kind": "infirmary", "command_id": cid}
    if cid == 401:
        return {"kind": "race", "command_id": cid}
    return {"kind": "command", "command_id": cid}


def _actions_match(actual: dict[str, Any], advised: dict[str, Any]) -> bool:
    ak = str(actual.get("kind") or "").lower()
    bk = str(advised.get("kind") or "").lower()
    if not ak or not bk:
        return False
    if ak == "training" and bk == "training":
        return str(actual.get("facility") or "").lower() == str(advised.get("facility") or "").lower()
    if ak == "event" and bk == "event":
        try:
            return int(actual.get("choice_slot") or 0) == int(advised.get("choice_slot") or 0)
        except (TypeError, ValueError):
            return False
    if ak == "race" and bk in ("race", "venus_race"):
        ap = int(actual.get("program_id") or 0)
        bp = int(advised.get("program_id") or 0)
        if ap > 0 and bp > 0:
            return ap == bp
        return True
    return ak == bk


def _snapshot_chara_metrics(state: dict[str, Any]) -> dict[str, int]:
    c = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
    return {
        "turn": int(c.get("turn") or 0),
        "spd": int(c.get("speed") or 0),
        "sta": int(c.get("stamina") or 0),
        "pow": int(c.get("power") or 0),
        "gut": int(c.get("guts") or 0),
        "wit": int(c.get("wiz") or 0),
        "sp": int(c.get("skill_point") or 0),
        "vital": int(c.get("vital") or 0),
        "mood": int(c.get("motivation") or 0),
    }


def _compute_metrics_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in ("spd", "sta", "pow", "gut", "wit", "sp", "vital", "mood"):
        diff = int(after.get(k, 0)) - int(before.get(k, 0))
        if diff != 0:
            out[k] = diff
    return out


def _extract_other_command_shards(command_shards: dict[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cid, shard in command_shards.items():
        name = _NON_TRAINING_CMD_NAMES.get(int(cid))
        if name and name not in out:
            out[name] = dict(shard)
    return out


def _extract_facility_table(state: dict[str, Any], command_shards: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    stat_names = {1: "Spd", 2: "Sta", 3: "Pow", 4: "Gut", 5: "Wit"}
    cmd_map = {101: "speed", 601: "speed", 105: "stamina", 602: "stamina", 102: "power", 603: "power", 103: "guts", 604: "guts", 106: "wiz", 605: "wiz"}
    eval_by_partner: dict[int, int] = {}
    chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
    for row in chara.get("evaluation_info_array") or []:
        if isinstance(row, dict):
            pid = int(row.get("target_id") or row.get("training_partner_id") or 0)
            if pid > 0:
                eval_by_partner[pid] = int(row.get("evaluation") or 0)
    rows: list[dict[str, Any]] = []
    cmd_arr = (
        (state.get("home_info") or {}).get("command_info_array")
        or (state.get("venus_data_set") or {}).get("command_info_array")
        or []
    )
    if not isinstance(cmd_arr, list):
        return rows
    for cmd in cmd_arr:
        if not isinstance(cmd, dict):
            continue
        cid = int(cmd.get("command_id") or 0)
        if cid not in cmd_map:
            continue
        gains: dict[str, int] = {}
        sp = 0
        energy = 0
        for item in cmd.get("params_inc_dec_info_array") or []:
            if not isinstance(item, dict):
                continue
            t = int(item.get("target_type") or 0)
            v = int(item.get("value") or 0)
            if t in stat_names and v:
                gains[stat_names[t]] = gains.get(stat_names[t], 0) + v
            elif t == 30:
                sp += v
            elif t == 10:
                energy += v
        partner_ids = [int(p) for p in (cmd.get("training_partner_array") or []) if not isinstance(p, bool)]
        friendships = [eval_by_partner[p] for p in partner_ids if p in eval_by_partner]
        shard = command_shards.get(cid)
        row_obj: dict[str, Any] = {
            "facility": cmd_map[cid],
            "command_id": cid,
            "gains": gains,
            "total_stat": sum(gains.values()),
            "sp": sp,
            "energy": energy,
            "fail_pct": int(cmd.get("failure_rate") or 0),
            "partners": len(partner_ids),
            "partner_ids": partner_ids,
            "shard": shard,
        }
        if friendships:
            row_obj["partner_bonds"] = friendships
        rows.append(row_obj)
    return rows


def _make_override_advice(
    original: Advice,
    *,
    action_type: str,
    facility: str | None,
    choice_slot: int | None,
    reason: str,
    state: dict[str, Any],
    event_view: dict[str, Any] | None,
    source_tag: str,
) -> Advice | None:
    """Build a properly typed Advice object for a Second Brain override."""
    sweepy_ref = f"Sweepy said: {original.headline}"

    if action_type == "event" and choice_slot is not None and 1 <= int(choice_slot) <= 6:
        slot = int(choice_slot)
        ev_name = (event_view or {}).get("event_name") or "Active Event"
        choice_count = len((event_view or {}).get("choices") or []) or int((original.action or {}).get("choice_count") or 3)
        return Advice(
            category="event",
            headline=f"⚡ PICK CHOICE #{slot}",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref} ({ev_name})",
            highlight_choice_slot=slot,
            raw_op=f"second_brain:event:{slot}",
            action={"kind": "event", "choice_slot": slot, "choice_count": choice_count},
        )

    if action_type == "wisdom":
        return Advice(
            category="wisdom",
            headline="⚡ ACTIVATE DARLEY ARABIAN (RED)",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            raw_op="second_brain:wisdom",
            action={"kind": "wisdom", "goddess": "Darley Arabian (Red)"},
        )

    if action_type == "training" and facility in _FACILITY_CMD_ID:
        cid = _FACILITY_CMD_ID[facility]
        headline, _cat, fac_key = COMMAND_LABELS[cid]
        return Advice(
            category="training",
            headline=f"⚡ {headline}",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            highlight_facility=fac_key,
            raw_op=f"second_brain:training:{facility}",
            action={"kind": "training", "command_id": cid, "facility": fac_key},
        )

    if action_type == "rest":
        return Advice(
            category="rest",
            headline="⚡ REST",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            raw_op="second_brain:rest",
            action={"kind": "rest", "command_id": 701},
        )

    if action_type == "outing":
        return Advice(
            category="outing",
            headline="⚡ RECREATION / OUTING",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            raw_op="second_brain:outing",
            action={"kind": "outing", "command_id": 301},
        )

    if action_type == "infirmary":
        return Advice(
            category="infirmary",
            headline="⚡ INFIRMARY",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            raw_op="second_brain:infirmary",
            action={"kind": "infirmary", "command_id": 801},
        )

    return None


class SecondBrain:
    """
    Two-tier Second Brain that reviews Sweepy's recommendation:
      1. Fast deterministic Grand Masters minmaxxer rules (Senior New Year -> SP,
         Pop Red on T48/T72/T78 before racing, Hold Red on T46-47/T70-71/T76-77,
         Red shard locking in Oct-Dec & GM Finale prep windows).
      2. Live LLM review via either:
           - `"agy"`: persistent headless Antigravity CLI (`agy --input-format stream-json`),
             using your signed-in Antigravity plan quota with prompt caching & run memory.
           - `"gemini"`: direct Gemini API (`google-genai`) via `GEMINI_API_KEY`.
    Also logs every reviewed turn to `snapshots/second_brain_logs/run_<ts>.jsonl`
    for post-run reflection and recursive prompt/rule improvement.
    """

    def __init__(
        self,
        *,
        mode: str = "agy",
        api_key: str = "",
        model: str = DEFAULT_AGY_MODEL,
        agy_binary: str | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.mode = self._norm_mode(mode)  # "agy" | "gemini" | "rules" | "off"
        self.api_key = str(api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        self.model = str(model or DEFAULT_AGY_MODEL).strip() or DEFAULT_AGY_MODEL
        self._agy_binary: str | None = agy_binary if agy_binary is not None else find_agy_binary()
        self._agy_session: _AgyStreamSession | None = None
        self._client: Any = None
        self._llm_exhausted: bool = False
        self._log_dir = Path(log_dir) if log_dir is not None else (PROJECT_ROOT / "snapshots" / "second_brain_logs")
        self._run_log_path: Path | None = None
        self._summary_written: bool = False
        self._decision_seq: int = 0
        self._last_decision_rec: dict[str, Any] | None = None
        self._run_stats: dict[str, Any] = self._fresh_run_stats()

    @staticmethod
    def _fresh_run_stats() -> dict[str, Any]:
        return {
            "trainee": "",
            "scenario": "",
            "decisions_total": 0,
            "agrees": 0,
            "overrides_rule": 0,
            "overrides_llm": 0,
            "compliance": {
                "followed_both": 0,
                "followed_second_brain": 0,
                "followed_sweepy": 0,
                "human_override": 0,
                "unreviewed": 0,
            },
            "tag_stats": {},  # tag -> {"total": n, "overrides": n, "human_overrides": n}
            "anchor_red_hits": {"T48": None, "T72": None, "T78": None},
            "bursts_activated": {"Red": 0, "Blue": 0, "Yellow": 0},
            "races": [],
        }

    @staticmethod
    def _compute_turn_tags(
        sweepy_advice: Advice,
        state: dict[str, Any],
        turn: int,
        scen_id: int,
        pyramid: dict[str, Any],
    ) -> list[str]:
        """Tag the strategic situation on this turn so post-run analysis can design Option 1 triggers."""
        tags: list[str] = []
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        vital = int(chara.get("vital") or 0)
        mood = int(chara.get("motivation") or 3)

        if turn <= 24:
            tags.append("year1")
        elif turn <= 48:
            tags.append("year2_classic")
        elif turn <= 72:
            tags.append("year3_senior")
        else:
            tags.append("finale")

        if (37 <= turn <= 40) or (61 <= turn <= 64):
            tags.append("summer")
        if turn == 49:
            tags.append("senior_new_year")
        if vital <= 45:
            tags.append("low_energy")
        if mood <= 3:
            tags.append("low_mood")

        cat = sweepy_advice.category
        if cat == "event":
            tags.append("multi_choice_event")
        elif cat == "race":
            if bool((sweepy_advice.action or {}).get("mandatory")):
                tags.append("mandatory_race")
            else:
                tags.append("voluntary_race")
        elif cat == "wisdom":
            tags.append("sweepy_pop_burst")
        elif cat in ("rest", "outing", "infirmary"):
            tags.append(f"sweepy_{cat}")
        elif cat == "training":
            tags.append("sweepy_training")

        if scen_id == 5 and pyramid:
            if turn in _RED_ANCHOR_TURNS:
                tags.append("red_anchor_turn")
            if (43 <= turn <= 47) or (67 <= turn <= 71) or (73 <= turn <= 77):
                tags.append("red_prep_window")
            if pyramid.get("ready_burst"):
                tags.append(f"burst_ready_{str(pyramid['ready_burst']).lower()}")
            if pyramid.get("active_goddess"):
                tags.append(f"goddess_active_{str(pyramid['active_goddess']).lower()}")
            next_slot = int(pyramid.get("bottom_count") or 0) + 1
            if next_slot in (1, 5) and not pyramid.get("ready_burst"):
                tags.append(f"slot{next_slot}_open")
            if pyramid.get("red_locked"):
                tags.append("red_locked")

        return tags

    @staticmethod
    def _norm_mode(raw: Any) -> str:
        val = str(raw or "agy").strip().lower()
        return val if val in ("agy", "gemini", "rules", "off") else "agy"

    def configure(
        self,
        *,
        mode: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        old_agy: _AgyStreamSession | None = None
        with self._lock:
            if mode is not None:
                new_mode = self._norm_mode(mode)
                if new_mode != self.mode:
                    self.mode = new_mode
                    self._llm_exhausted = False
                    if new_mode == "agy" and not self._agy_binary:
                        self._agy_binary = find_agy_binary()
                    if new_mode != "agy" and self._agy_session is not None:
                        old_agy = self._agy_session
                        self._agy_session = None
            if api_key is not None:
                new_key = str(api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
                if new_key != self.api_key:
                    self.api_key = new_key
                    self._client = None
                    self._llm_exhausted = False
            if model is not None:
                new_model = str(model or DEFAULT_AGY_MODEL).strip() or DEFAULT_AGY_MODEL
                if new_model != self.model:
                    self.model = new_model
                    self._llm_exhausted = False
                    if self._agy_session is not None:
                        old_agy = self._agy_session
                        self._agy_session = None
        if old_agy is not None:
            old_agy.close()

    def reset_session(self, *, final_state: dict[str, Any] | None = None, mdb: MasterDB | None = None) -> None:
        """Flush summary (if a run was logged), reset persistent LLM session & rotate reflection log."""
        if final_state is not None and mdb is not None:
            self.record_run_summary(final_state, mdb, completed=False)
        with self._lock:
            sess = self._agy_session
            self._agy_session = None
            self._run_log_path = None
            self._summary_written = False
            self._decision_seq = 0
            self._last_decision_rec = None
            self._run_stats = self._fresh_run_stats()
        if sess is not None:
            sess.close()

    def close(self, *, final_state: dict[str, Any] | None = None, mdb: MasterDB | None = None) -> None:
        self.reset_session(final_state=final_state, mdb=mdb)

    def _get_client(self) -> Any:
        with self._lock:
            if not self.api_key:
                return None
            if self._client is None:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            return self._client

    def _get_agy_session(self) -> _AgyStreamSession | None:
        with self._lock:
            if not self._agy_binary:
                self._agy_binary = find_agy_binary()
            if not self._agy_binary:
                return None
            eff_model = resolve_agy_model(self.model)
            if self._agy_session is None or self._agy_session.model != eff_model:
                if self._agy_session is not None:
                    self._agy_session.close()
                self._agy_session = _AgyStreamSession(self._agy_binary, eff_model)
            return self._agy_session

    def has_llm_ready(self) -> bool:
        with self._lock:
            if self._llm_exhausted:
                return False
            if self.mode == "agy":
                if not self._agy_binary:
                    self._agy_binary = find_agy_binary()
                return bool(self._agy_binary)
            if self.mode == "gemini":
                return bool(self.api_key)
            return False

    def llm_backend_label(self) -> str:
        with self._lock:
            if self.mode == "agy":
                return f"Antigravity ({resolve_agy_model(self.model)})"
            if self.mode == "gemini":
                return f"Gemini ({self.model})"
            return self.mode

    def _append_log_record(self, rec: dict[str, Any]) -> None:
        try:
            with self._lock:
                if self._run_log_path is None:
                    self._log_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
                    self._run_log_path = self._log_dir / f"run_{ts}.jsonl"
                path = self._run_log_path
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log_turn(
        self,
        *,
        ctx: dict[str, Any],
        state: dict[str, Any],
        sweepy_advice: Advice,
        sweepy_raw_decision: dict[str, Any],
        turn_tags: list[str],
        source: str,
        verdict: str,
        final_advice: Advice,
        reason: str,
        latency_ms: int,
        usage: dict[str, Any] | None = None,
    ) -> None:
        try:
            with self._lock:
                self._decision_seq += 1
                dec_id = self._decision_seq
                eff_model = resolve_agy_model(self.model) if self.mode == "agy" else self.model
                cur_mode = self.mode

                self._run_stats["trainee"] = str(ctx.get("trainee") or self._run_stats["trainee"])
                self._run_stats["scenario"] = str(ctx.get("scenario") or self._run_stats["scenario"])
                self._run_stats["decisions_total"] += 1
                if verdict == "override":
                    if source.startswith("rule"):
                        self._run_stats["overrides_rule"] += 1
                    else:
                        self._run_stats["overrides_llm"] += 1
                else:
                    self._run_stats["agrees"] += 1

                tag_stats = self._run_stats["tag_stats"]
                for tag in turn_tags:
                    st = tag_stats.setdefault(tag, {"total": 0, "overrides": 0, "human_overrides": 0})
                    st["total"] += 1
                    if verdict == "override":
                        st["overrides"] += 1

                # Track Red anchor hit if Red is currently active on T48 / T72 / T78
                turn = int(ctx.get("turn") or 0)
                if turn in _RED_ANCHOR_TURNS:
                    pyr = ctx.get("gm_pyramid") if isinstance(ctx.get("gm_pyramid"), dict) else {}
                    key = f"T{turn}"
                    if pyr.get("active_goddess") == "Red":
                        self._run_stats["anchor_red_hits"][key] = True
                    elif self._run_stats["anchor_red_hits"].get(key) is None:
                        self._run_stats["anchor_red_hits"][key] = False

                self._last_decision_rec = {
                    "decision_id": dec_id,
                    "turn": turn,
                    "verdict": verdict,
                    "turn_tags": list(turn_tags),
                    "sweepy_action": dict(sweepy_advice.action or {}),
                    "sweepy_headline": sweepy_advice.headline,
                    "final_action": dict(final_advice.action or {}),
                    "final_headline": final_advice.headline,
                    "before_metrics": _snapshot_chara_metrics(state),
                    "executed": False,
                }

            rec: dict[str, Any] = {
                "record_type": "decision",
                "decision_id": dec_id,
                "ts": datetime.now().isoformat(timespec="seconds"),
                "turn": int(ctx.get("turn") or 0),
                "turn_tags": list(turn_tags),
                "context": ctx,
                "sweepy_raw_decision": sweepy_raw_decision,
                "second_brain": {
                    "mode": cur_mode,
                    "model": eff_model,
                    "source": source,
                    "verdict": verdict,
                    "final_headline": final_advice.headline,
                    "final_category": final_advice.category,
                    "final_action": final_advice.action,
                    "reason": reason,
                    "latency_ms": latency_ms,
                },
            }
            if usage:
                rec["second_brain"]["usage"] = usage
            self._append_log_record(rec)
        except Exception:
            pass

    def record_execution(
        self,
        actual_action: dict[str, Any],
        after_state: dict[str, Any],
        *,
        result_state: int | None = None,
        before_state: dict[str, Any] | None = None,
    ) -> None:
        """Log what the player actually executed, whether they followed Sweepy or 2nd Brain, and the turn delta."""
        try:
            after_metrics = _snapshot_chara_metrics(after_state)
            after_pyr = parse_gm_pyramid(after_state)
            turn = after_metrics["turn"]

            with self._lock:
                # Only log executions once a run log is active (or if we have a pending decision)
                last = self._last_decision_rec
                if last is None and self._run_log_path is None:
                    return

                dec_id: int | None = None
                compliance = "unreviewed"
                before_metrics = _snapshot_chara_metrics(before_state) if isinstance(before_state, dict) else {}
                matched_tags: list[str] = []

                if last is not None and not last.get("executed"):
                    dec_id = int(last["decision_id"])
                    if not before_metrics:
                        before_metrics = dict(last.get("before_metrics") or {})
                    matched_tags = list(last.get("turn_tags") or [])
                    sw_act = last.get("sweepy_action") or {}
                    fn_act = last.get("final_action") or {}
                    if last.get("verdict") == "override":
                        if _actions_match(actual_action, fn_act):
                            compliance = "followed_second_brain"
                        elif _actions_match(actual_action, sw_act):
                            compliance = "followed_sweepy"
                        else:
                            compliance = "human_override"
                    else:
                        if _actions_match(actual_action, sw_act) or _actions_match(actual_action, fn_act):
                            compliance = "followed_both"
                        else:
                            compliance = "human_override"
                    last["executed"] = True

                self._run_stats["compliance"][compliance] = self._run_stats["compliance"].get(compliance, 0) + 1
                if compliance == "human_override":
                    for tag in matched_tags:
                        st = self._run_stats["tag_stats"].setdefault(tag, {"total": 0, "overrides": 0, "human_overrides": 0})
                        st["human_overrides"] += 1

                if actual_action.get("kind") == "wisdom":
                    gcol = str(actual_action.get("goddess") or after_pyr.get("active_goddess") or "")
                    if gcol in self._run_stats["bursts_activated"]:
                        self._run_stats["bursts_activated"][gcol] += 1
                    if gcol == "Red" and turn in _RED_ANCHOR_TURNS:
                        self._run_stats["anchor_red_hits"][f"T{turn}"] = True

            delta = _compute_metrics_delta(before_metrics, after_metrics) if before_metrics else {}
            rec: dict[str, Any] = {
                "record_type": "execution",
                "decision_id": dec_id,
                "ts": datetime.now().isoformat(timespec="seconds"),
                "turn": turn,
                "actual_action": actual_action,
                "compliance": compliance,
                "delta": delta,
            }
            if result_state is not None:
                rec["command_result_state"] = int(result_state)
            if after_pyr:
                rec["gm_after"] = {
                    "active_goddess": after_pyr.get("active_goddess"),
                    "ready_burst": after_pyr.get("ready_burst"),
                    "bottom_count": after_pyr.get("bottom_count"),
                    "projected_burst": after_pyr.get("projected_burst"),
                }
            self._append_log_record(rec)
        except Exception:
            pass

    def record_race_result(
        self,
        *,
        turn: int,
        program_id: int,
        race_name: str,
        result_rank: int,
        state: dict[str, Any],
        target_rank: int | None = None,
        mandatory: bool = False,
    ) -> None:
        """Log race finish outcome (including whether Red burst was active on T48/T72/T78)."""
        try:
            pyr = parse_gm_pyramid(state)
            active_g = pyr.get("active_goddess") if pyr else None
            red_active = active_g == "Red"
            with self._lock:
                if self._run_log_path is None:
                    return
                if turn in _RED_ANCHOR_TURNS:
                    self._run_stats["anchor_red_hits"][f"T{turn}"] = red_active
                entry = {
                    "turn": int(turn),
                    "program_id": int(program_id),
                    "race_name": race_name,
                    "result_rank": int(result_rank),
                    "red_active": red_active,
                    "active_goddess": active_g,
                    "mandatory": bool(mandatory),
                    "target_rank": target_rank,
                }
                self._run_stats["races"].append(entry)

            self._append_log_record({
                "record_type": "race_result",
                "ts": datetime.now().isoformat(timespec="seconds"),
                **entry,
            })
        except Exception:
            pass

    def record_run_summary(
        self,
        state: dict[str, Any],
        mdb: MasterDB,
        *,
        completed: bool = True,
    ) -> None:
        """Write an end-of-run scorecard summarizing Sweepy vs Second Brain vs Human compliance."""
        try:
            with self._lock:
                if self._run_log_path is None or self._summary_written or self._decision_seq == 0:
                    return
                self._summary_written = True
                stats_snap = json.loads(json.dumps(self._run_stats))

            chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
            pyr = parse_gm_pyramid(state)
            races = stats_snap.get("races") or []
            wins = sum(1 for r in races if int(r.get("result_rank") or 99) == 1)

            summary = {
                "record_type": "run_summary",
                "ts": datetime.now().isoformat(timespec="seconds"),
                "completed": bool(completed),
                "trainee": mdb.card_name(chara.get("card_id")) if chara.get("card_id") else stats_snap.get("trainee"),
                "scenario": stats_snap.get("scenario"),
                "final_turn": int(chara.get("turn") or 0),
                "final_stats": {
                    "spd": int(chara.get("speed") or 0),
                    "sta": int(chara.get("stamina") or 0),
                    "pow": int(chara.get("power") or 0),
                    "gut": int(chara.get("guts") or 0),
                    "wit": int(chara.get("wiz") or 0),
                },
                "final_sp": int(chara.get("skill_point") or 0),
                "goddess_levels": pyr.get("levels") if pyr else {},
                "anchor_red_hits": stats_snap["anchor_red_hits"],
                "bursts_activated": stats_snap["bursts_activated"],
                "races": {
                    "total": len(races),
                    "wins": wins,
                    "results": races,
                },
                "decisions": {
                    "total": stats_snap["decisions_total"],
                    "agrees": stats_snap["agrees"],
                    "overrides_rule": stats_snap["overrides_rule"],
                    "overrides_llm": stats_snap["overrides_llm"],
                },
                "compliance": stats_snap["compliance"],
                "tag_stats": stats_snap["tag_stats"],
            }
            self._append_log_record(summary)
        except Exception:
            pass

    def review(
        self,
        sweepy_advice: Advice,
        decision: dict[str, Any],
        state: dict[str, Any],
        mdb: MasterDB,
        *,
        event_view: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Advice, str]:
        """
        Review Sweepy's Advice. Returns (final_advice, log_summary).
        """
        with self._lock:
            mode = self.mode
        if mode == "off":
            return sweepy_advice, ""

        # Skip non-strategic / terminal / mid-race screens
        if sweepy_advice.category in ("continue", "searching", "error", "finish", "info"):
            return sweepy_advice, ""

        t0 = time.monotonic()
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        turn = int(chara.get("turn") or 0)
        scen_id = int(chara.get("scenario_id") or (5 if isinstance(state.get("venus_data_set"), dict) else 3))
        pyramid = parse_gm_pyramid(state) if scen_id == 5 else {}
        turn_tags = self._compute_turn_tags(sweepy_advice, state, turn, scen_id, pyramid)

        # ---- Tier 1: Deterministic high-confidence overrides ----
        rule_adv, rule_note, force_llm_hold_red = self._apply_rules(
            sweepy_advice, state, mdb, event_view, turn, scen_id, pyramid
        )
        ctx = self._build_context(
            sweepy_advice,
            state,
            mdb,
            event_view,
            turn,
            scen_id,
            pyramid,
            hold_red_hint=force_llm_hold_red,
        )
        if rule_adv is not None:
            self._log_turn(
                ctx=ctx,
                state=state,
                sweepy_advice=sweepy_advice,
                sweepy_raw_decision=decision,
                turn_tags=turn_tags,
                source="rule",
                verdict="override",
                final_advice=rule_adv,
                reason=rule_note,
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return rule_adv, rule_note

        # ---- Tier 2: Live LLM Second Brain (Antigravity CLI or Gemini API) ----
        if self.has_llm_ready():
            if cancel_event is not None and cancel_event.is_set():
                return sweepy_advice, ""
            if mode == "agy":
                llm_adv, llm_note, meta = self._review_agy(
                    sweepy_advice,
                    ctx,
                    state,
                    event_view,
                    cancel_event=cancel_event,
                )
            else:
                llm_adv, llm_note, meta = self._review_gemini(
                    sweepy_advice,
                    ctx,
                    state,
                    event_view,
                )
            if llm_adv is not None:
                self._log_turn(
                    ctx=ctx,
                    state=state,
                    sweepy_advice=sweepy_advice,
                    sweepy_raw_decision=decision,
                    turn_tags=turn_tags,
                    source=mode,
                    verdict=str(meta.get("verdict") or "agree"),
                    final_advice=llm_adv,
                    reason=str(meta.get("reason") or llm_note),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    usage=meta.get("usage"),
                )
                return llm_adv, llm_note
            if llm_note and not force_llm_hold_red:
                self._log_turn(
                    ctx=ctx,
                    state=state,
                    sweepy_advice=sweepy_advice,
                    sweepy_raw_decision=decision,
                    turn_tags=turn_tags,
                    source=f"{mode}_fallback",
                    verdict="agree",
                    final_advice=sweepy_advice,
                    reason=llm_note,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                return sweepy_advice, llm_note

        # Fallback if Hold-Red triggered while LLM was off/unavailable
        if force_llm_hold_red:
            fb_adv = self._fallback_hold_red(sweepy_advice, state, pyramid, turn)
            if fb_adv is not None:
                note = f"2nd Brain Rule OVERRIDE: Hold Red burst for T{next_red_anchor(turn)[0]}"
                self._log_turn(
                    ctx=ctx,
                    state=state,
                    sweepy_advice=sweepy_advice,
                    sweepy_raw_decision=decision,
                    turn_tags=turn_tags,
                    source="rule_fallback",
                    verdict="override",
                    final_advice=fb_adv,
                    reason=note,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                return fb_adv, note

        if mode == "rules":
            self._log_turn(
                ctx=ctx,
                state=state,
                sweepy_advice=sweepy_advice,
                sweepy_raw_decision=decision,
                turn_tags=turn_tags,
                source="rules",
                verdict="agree",
                final_advice=sweepy_advice,
                reason="No rule override triggered",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
        return sweepy_advice, ""

    def _apply_rules(
        self,
        sweepy_advice: Advice,
        state: dict[str, Any],
        mdb: MasterDB,
        event_view: dict[str, Any] | None,
        turn: int,
        scen_id: int,
        pyramid: dict[str, Any],
    ) -> tuple[Advice | None, str, bool]:
        # Rule 1a: Senior Year New Year ("New Year's Shrine Visit", Turn 49) -> Pick SP (Choice #3)
        # Rule 1b: "Extra Training" (-5 Energy / +5 single stat vs +5 Energy) -> Always pick +5 Energy (Choice #2)
        if sweepy_advice.category == "event":
            events = state.get("unchecked_event_array") or []
            ev0 = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else {}
            story_id = int(ev0.get("story_id") or 0)
            ev_name = (event_view or {}).get("event_name") or (mdb.story_name(story_id) if story_id else "")
            ev_low = ev_name.lower()

            if ev_low == "extra training":
                energy_slot = 2
                for c in (event_view or {}).get("choices") or []:
                    if "Energy +5" in str(c.get("energy") or ""):
                        energy_slot = int(c["slot"])
                        break
                if sweepy_advice.highlight_choice_slot != energy_slot:
                    overridden = _make_override_advice(
                        sweepy_advice,
                        action_type="event",
                        facility=None,
                        choice_slot=energy_slot,
                        reason="Extra Training -> Always take +5 Energy (Choice #1 is only +5 to 1 stat, not +25)",
                        state=state,
                        event_view=event_view,
                        source_tag="2nd Brain",
                    )
                    if overridden is not None:
                        return overridden, f"2nd Brain OVERRIDE: Extra Training -> Choice #{energy_slot} (+5 Energy)", False

            is_senior_ny = (
                "shrine visit" in ev_low
                or (turn == 49 and story_id > 0 and story_id % 1000 == 102)
            )
            if is_senior_ny:
                sp_slot = 3
                for c in (event_view or {}).get("choices") or []:
                    if "SP +" in str(c.get("stats") or ""):
                        sp_slot = int(c["slot"])
                        break
                if sweepy_advice.highlight_choice_slot != sp_slot:
                    overridden = _make_override_advice(
                        sweepy_advice,
                        action_type="event",
                        facility=None,
                        choice_slot=sp_slot,
                        reason="Senior New Year -> Pick SP (+35) instead of Stats",
                        state=state,
                        event_view=event_view,
                        source_tag="2nd Brain",
                    )
                    if overridden is not None:
                        return overridden, f"2nd Brain OVERRIDE: Senior New Year -> Choice #{sp_slot} (SP)", False

        if scen_id != 5 or not pyramid:
            return None, "", False

        # Rule 2: Pop ready RED burst BEFORE acting on T48 (Classic Late Dec -> WBC),
        # T72 (Senior Late Dec -> Super WBC), or before racing on T78 (GM Final).
        # Note: WBC & Super WBC trigger immediately after the T48/T72 turn action with NO Wisdom button!
        should_pop_red_now = (
            pyramid.get("ready_burst") == "Red"
            and not pyramid.get("active_goddess")
            and (
                (turn in (48, 72) and sweepy_advice.category in ("race", "training", "rest", "outing"))
                or (turn == 78 and sweepy_advice.category == "race")
            )
        )
        if should_pop_red_now:
            overridden = _make_override_advice(
                sweepy_advice,
                action_type="wisdom",
                facility=None,
                choice_slot=None,
                reason=f"Pop RED burst BEFORE T{turn} action/race for +35% Race Bonus!",
                state=state,
                event_view=event_view,
                source_tag="2nd Brain",
            )
            if overridden is not None:
                return overridden, f"2nd Brain OVERRIDE: Pop RED before T{turn} action/race", False

        # Rule 3: Flag if Sweepy wants to pop a ready RED burst 1-5 turns BEFORE T48 / T72 / T78.
        # Popping consumes the current turn with 0 fragments, leaving only (turns_left - 1) turns to rebuild 8 fragments!
        anchor, turns_left = next_red_anchor(turn)
        if (
            turns_left in (1, 2, 3, 4, 5)
            and pyramid.get("ready_burst") == "Red"
            and sweepy_advice.category == "wisdom"
        ):
            return None, "", True

        # Rule 4: Actively aim for RED shards in Red-anchor prep windows (Classic Oct-Dec T43-47,
        # Senior Oct-Dec T67-71, GM Finale prep T73-77) when Red isn't locked yet AND 8/8 is still reachable.
        in_red_window = (43 <= turn <= 47) or (67 <= turn <= 71) or (73 <= turn <= 77)
        bottom_count = int(pyramid.get("bottom_count") or 0)
        frags_needed = max(0, 8 - bottom_count)
        red_still_reachable = frags_needed <= (2 * max(0, turns_left))
        if (
            in_red_window
            and red_still_reachable
            and not pyramid.get("ready_burst")
            and not pyramid.get("red_locked")
            and sweepy_advice.category == "training"
        ):
            cmd_shards = pyramid.get("command_shards") or {}
            facs = _extract_facility_table(state, cmd_shards)
            picked_fac = str((sweepy_advice.action or {}).get("facility") or sweepy_advice.highlight_facility or "")
            picked_row = next((f for f in facs if f["facility"] == picked_fac), None)
            picked_is_red = bool(picked_row and (picked_row.get("shard") or {}).get("color") == "Red")

            if not picked_is_red:
                next_slot = bottom_count + 1  # 1..8
                slot1 = pyramid.get("slot1")
                slot5 = pyramid.get("slot5")
                counts = pyramid.get("counts") or {"Red": 0, "Blue": 0, "Yellow": 0}
                # Need Red urgently if: next slot is color-setting (1 or 5), OR Red is one of the two
                # candidate colors and is tied/behind the rival color!
                need_red = (
                    next_slot in (1, 5)
                    or (slot1 == "Red" and slot5 and slot5 != "Red" and counts["Red"] <= counts[slot5])
                    or (slot5 == "Red" and slot1 and slot1 != "Red" and counts["Red"] <= counts[slot1])
                )
                if need_red:
                    red_candidates = [
                        f for f in facs
                        if (f.get("shard") or {}).get("color") == "Red" and f["fail_pct"] <= 18
                    ]
                    if red_candidates:
                        best_red = max(
                            red_candidates,
                            key=lambda f: (1 if (f.get("shard") or {}).get("double") else 0, f["total_stat"] + f["sp"]),
                        )
                        # If we need >1 fragment/turn to reach 8/8 in time, don't sacrifice a massive stat click for a weak 1-shard Red!
                        tight_pace = frags_needed > max(1, turns_left)
                        best_is_double = bool((best_red.get("shard") or {}).get("double"))
                        picked_val = int(picked_row["total_stat"] + picked_row["sp"]) if picked_row else 0
                        red_val = int(best_red["total_stat"] + best_red["sp"])
                        worth_override = (not tight_pace) or best_is_double or (picked_val - red_val <= 18)
                        if worth_override:
                            slot_reason = f"Lock Slot {next_slot} RED" if next_slot in (1, 5) else "Build RED majority"
                            overridden = _make_override_advice(
                                sweepy_advice,
                                action_type="training",
                                facility=best_red["facility"],
                                choice_slot=None,
                                reason=f"{slot_reason} for T{anchor} (+{best_red['total_stat']} stat, {best_red['fail_pct']}% fail)",
                                state=state,
                                event_view=event_view,
                                source_tag="2nd Brain",
                            )
                            if overridden is not None:
                                return overridden, f"2nd Brain OVERRIDE: {slot_reason} -> {best_red['facility'].upper()} (for T{anchor})", False

        return None, "", False

    def _fallback_hold_red(
        self,
        sweepy_advice: Advice,
        state: dict[str, Any],
        pyramid: dict[str, Any],
        turn: int,
    ) -> Advice | None:
        anchor, _ = next_red_anchor(turn)
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        vital = int(chara.get("vital") or 50)
        facs = _extract_facility_table(state, pyramid.get("command_shards") or {})
        safe = [f for f in facs if f["fail_pct"] <= 15]
        if vital < 35 or not safe:
            return _make_override_advice(
                sweepy_advice,
                action_type="rest",
                facility=None,
                choice_slot=None,
                reason=f"HOLD RED burst for T{anchor}! Rest safely this turn.",
                state=state,
                event_view=None,
                source_tag="2nd Brain",
            )
        best = max(safe, key=lambda f: f["total_stat"] + f["sp"])
        return _make_override_advice(
            sweepy_advice,
            action_type="training",
            facility=best["facility"],
            choice_slot=None,
            reason=f"HOLD RED burst for T{anchor}! Train {best['facility'].title()} instead.",
            state=state,
            event_view=None,
            source_tag="2nd Brain",
        )

    def _build_context(
        self,
        sweepy_advice: Advice,
        state: dict[str, Any],
        mdb: MasterDB,
        event_view: dict[str, Any] | None,
        turn: int,
        scen_id: int,
        pyramid: dict[str, Any],
        *,
        hold_red_hint: bool,
    ) -> dict[str, Any]:
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        anchor, turns_to_anchor = next_red_anchor(turn)
        ctx: dict[str, Any] = {
            "trainee": mdb.card_name(chara.get("card_id")),
            "scenario": "Grand Masters" if scen_id == 5 else "Grand Live",
            "calendar": turn_calendar_label(turn),
            "turn": turn,
            "next_red_anchor_turn": anchor,
            "turns_until_red_anchor": turns_to_anchor,
            "energy": f"{chara.get('vital', 0)}/{chara.get('max_vital', 100)}",
            "mood": int(chara.get("motivation") or 3),
            "sp": int(chara.get("skill_point") or 0),
            "stats": {
                "spd": f"{chara.get('speed', 0)}/{chara.get('max_speed', 1500)}",
                "sta": f"{chara.get('stamina', 0)}/{chara.get('max_stamina', 1400)}",
                "pow": f"{chara.get('power', 0)}/{chara.get('max_power', 1500)}",
                "gut": f"{chara.get('guts', 0)}/{chara.get('max_guts', 1300)}",
                "wit": f"{chara.get('wiz', 0)}/{chara.get('max_wiz', 1300)}",
            },
            "sweepy_pick": {
                "category": sweepy_advice.category,
                "headline": sweepy_advice.headline,
                "subline": sweepy_advice.subline,
                "action": sweepy_advice.action,
            },
        }
        if pyramid:
            cmd_shards = pyramid.get("command_shards") or {}
            other_shards = _extract_other_command_shards(cmd_shards)
            gm_pyr_ctx: dict[str, Any] = {
                "goddess_levels": pyramid["levels"],
                "active_goddess": pyramid["active_goddess"],
                "ready_burst": pyramid["ready_burst"],
                "projected_burst": pyramid["projected_burst"],
                "bottom_count": pyramid["bottom_count"],
                "bottom_slots": {str(k): v for k, v in sorted((pyramid.get("bottom_slots") or {}).items())},
                "slot1": pyramid["slot1"],
                "slot5": pyramid["slot5"],
                "counts": pyramid["counts"],
                "red_locked": pyramid["red_locked"],
            }
            if other_shards:
                gm_pyr_ctx["other_command_shards"] = other_shards
            ctx["gm_pyramid"] = gm_pyr_ctx
            ctx["facilities"] = _extract_facility_table(state, cmd_shards)
        else:
            ctx["facilities"] = _extract_facility_table(state, {})

        if event_view and event_view.get("choices"):
            ctx["active_event"] = event_view

        if hold_red_hint:
            frag_turns_left = max(0, turns_to_anchor - 1)
            if turns_to_anchor <= 4:
                ctx["urgent_hint"] = (
                    f"CRITICAL: Sweepy wants to pop a ready RED burst on T{turn} ({turns_to_anchor} turns before T{anchor}). "
                    f"Popping consumes T{turn} with 0 fragments, leaving ONLY {frag_turns_left} turn(s) to rebuild 8 fragments "
                    f"(MATHEMATICALLY IMPOSSIBLE!). OVERRIDE to HOLD Red and take a safe training/rest/outing instead!"
                )
            else:
                ctx["urgent_hint"] = (
                    f"WARNING: Sweepy wants to pop a ready RED burst on T{turn} (5 turns before T{anchor}). "
                    f"Popping consumes T{turn} with 0 fragments, leaving ONLY 4 fragment turns to collect 8 fragments (2.0/turn required!). "
                    f"STRONGLY PREFER OVERRIDING to HOLD Red unless facilities are an insane highroll AND Ancestors passion can realistically rebuild 8 fragments in 4 turns!"
                )

        return ctx

    def _apply_llm_verdict(
        self,
        parsed: dict[str, Any],
        sweepy_advice: Advice,
        state: dict[str, Any],
        event_view: dict[str, Any] | None,
        *,
        source_tag: str,
        usage: dict[str, Any] | None = None,
    ) -> tuple[Advice | None, str, dict[str, Any]]:
        verdict = str(parsed.get("verdict") or "agree").strip().lower()
        reason = str(parsed.get("reason") or "").strip()[:110]
        meta: dict[str, Any] = {"verdict": verdict, "reason": reason, "usage": usage}

        if verdict != "override":
            sub = sweepy_advice.subline
            note = f"✓ 2nd Brain: {reason}" if reason else "✓ 2nd Brain agrees"
            merged_sub = f"{sub}  |  {note}" if sub else note
            annotated = Advice(
                category=sweepy_advice.category,
                headline=sweepy_advice.headline,
                subline=merged_sub,
                extra_lines=list(sweepy_advice.extra_lines),
                highlight_facility=sweepy_advice.highlight_facility,
                highlight_choice_slot=sweepy_advice.highlight_choice_slot,
                raw_op=sweepy_advice.raw_op,
                action=dict(sweepy_advice.action),
            )
            return annotated, f"{source_tag} AGREE: {reason or 'ok'}", meta

        action_type = str(parsed.get("action_type") or "").strip().lower()
        facility = parsed.get("facility")
        facility_str = str(facility).strip().lower() if isinstance(facility, str) and facility.strip() else None
        raw_slot = parsed.get("choice_slot")
        slot_int = int(raw_slot) if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) else None

        overridden = _make_override_advice(
            sweepy_advice,
            action_type=action_type,
            facility=facility_str,
            choice_slot=slot_int,
            reason=reason or "Strategic override",
            state=state,
            event_view=event_view,
            source_tag=source_tag,
        )
        if overridden is not None:
            return overridden, f"{source_tag} OVERRIDE -> {overridden.headline} ({reason})", meta
        return None, "", meta

    def _review_agy(
        self,
        sweepy_advice: Advice,
        ctx: dict[str, Any],
        state: dict[str, Any],
        event_view: dict[str, Any] | None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Advice | None, str, dict[str, Any]]:
        try:
            sess = self._get_agy_session()
            if sess is None:
                return None, "2nd Brain: agy CLI not found — using built-in GM Rules", {}

            turn_json = json.dumps(ctx, ensure_ascii=False)
            first_prompt = (
                f"{SECOND_BRAIN_SYSTEM_PROMPT}\n"
                "CRITICAL OPERATING CONSTRAINTS:\n"
                "- Do NOT call any tools, do NOT read or edit any files, do NOT run any commands.\n"
                "- For this turn AND every subsequent turn message in this career session, reply ONLY "
                "with the single raw JSON object (no markdown fences, no commentary).\n\n"
                f"TURN STATE:\n{turn_json}"
            )
            followup_prompt = (
                "Next turn in this career (no tools; reply ONLY with the single raw JSON object):\n"
                f"{turn_json}"
            )

            res, err = sess.ask(first_prompt, followup_prompt, cancel_event=cancel_event)
            if err == "cancelled":
                return None, "", {}
            if err or not isinstance(res, dict):
                low = (err or "").lower()
                if any(tok in low for tok in ("quota", "authentication required", "not authenticated", "login")):
                    with self._lock:
                        self._llm_exhausted = True
                    return None, f"2nd Brain: agy unavailable ({err[:75]}) — using built-in GM Rules", {}
                return None, f"2nd Brain fallback (agy: {err[:80]})", {}

            status = str(res.get("status") or "").upper()
            if status and status != "SUCCESS":
                err_txt = str(res.get("error") or status)
                low = err_txt.lower()
                if any(tok in low for tok in ("quota", "limit", "auth", "exhausted", "credit")):
                    with self._lock:
                        self._llm_exhausted = True
                    return None, f"2nd Brain: agy quota/auth ({err_txt[:70]}) — using built-in GM Rules", {}
                return None, f"2nd Brain fallback (agy {status}: {err_txt[:70]})", {}

            raw_text = str(res.get("response") or "").strip()
            parsed = _extract_json_object(raw_text)
            if not isinstance(parsed, dict):
                return None, "2nd Brain fallback (agy returned non-JSON)", {}

            usage = res.get("usage") if isinstance(res.get("usage"), dict) else None
            return self._apply_llm_verdict(
                parsed,
                sweepy_advice,
                state,
                event_view,
                source_tag="AGY 2nd Brain",
                usage=usage,
            )
        except Exception as exc:
            return None, f"2nd Brain fallback (agy error: {type(exc).__name__}: {str(exc)[:70]})", {}

    def _review_gemini(
        self,
        sweepy_advice: Advice,
        ctx: dict[str, Any],
        state: dict[str, Any],
        event_view: dict[str, Any] | None,
    ) -> tuple[Advice | None, str, dict[str, Any]]:
        try:
            client = self._get_client()
            if client is None:
                return None, "", {}
            from google.genai import types

            prompt = json.dumps(ctx, ensure_ascii=False)
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": SECOND_BRAIN_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "temperature": 0.1,
                "max_output_tokens": 180,
            }
            try:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass

            resp = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            raw_text = str(getattr(resp, "text", "") or "").strip()
            parsed = _extract_json_object(raw_text)
            if not isinstance(parsed, dict):
                return None, "", {}

            return self._apply_llm_verdict(
                parsed,
                sweepy_advice,
                state,
                event_view,
                source_tag="Gemini 2nd Brain",
            )
        except Exception as exc:
            err_txt = str(exc)
            if "402" in err_txt or "RESOURCE_EXHAUSTED" in err_txt or "credits are depleted" in err_txt.lower():
                with self._lock:
                    self._llm_exhausted = True
                return None, "2nd Brain: Gemini credits depleted (402) — using built-in GM Rules", {}
            return None, f"2nd Brain fallback (Gemini error: {type(exc).__name__}: {err_txt[:80]})", {}

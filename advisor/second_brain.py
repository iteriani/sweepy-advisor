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
        max_turns: int = 24,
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
You are an independent expert coach for Umamusume: Pretty Derby (Grand Masters & Grand Live),
making your OWN optimal move directly from the live game state (you do NOT see any other bot's pick).
Base every decision on expert Grand Masters strategy (Catcherlp GM Guide + Victoria Frontier/EGoose)
and the user's explicit priorities below.

EXPERT STRATEGY & USER PRIORITIES (HIGHEST PRIORITY FIRST):
1. KEY EVENT RULES & ACCURATE PAYOFFS:
   - SENIOR YEAR NEW YEAR ("New Year's Shrine Visit", Turn 49): ALWAYS pick Choice #3 (SP +35) over All Stats (+8 each) or Energy (+30).
   - EXTRA TRAINING (post-training -5 Energy vs +5 Energy event): Choice #1 ONLY gives +5 to 1 trained stat for -5 Energy (NOT +25 stats!). Pick Choice #2 (+5 Energy) whenever energy is NOT already nearly full (`vital <= max_vital - 5`); only take Choice #1 if energy is already capped (~96-100%+).
   - CLASSIC YEAR NEW YEAR ("New Year's Resolutions", Turn 25): Choice #1 ONLY gives +25 to 1 single stat (NOT +50!). Choice #2 = Energy +20, Choice #3 = SP +20. Prefer Energy +20 if low energy, or SP +20 if energy is high (e.g., after T24 Red Burst).
   - ANCESTORS POST-TRAINING ("A Change of Pace with the Goddesses"): Choice #1 = +1 RED Fragment + SP +4~9, Choice #2 = +1 BLUE Fragment + Spd +4, Choice #3 = +1 YELLOW Fragment + Sta +4. CRITICAL: When `gm_pyramid.bottom_count == 8` OR `gm_pyramid.active_goddess` is non-null, this event adds ZERO fragments — it is purely a stat pick (SP vs Spd vs Sta), so NEVER pick or override for a fragment color when the pyramid is full/active! Also if a color is NOT in Slot 1/5 (or the pyramid is already locked), pick by stat value instead of forcing a dead fragment color.
   - On small events (+10 Energy vs +10 minor stats), value Energy strongly whenever below ~75 energy; note "Mystery Fortune Ritual!" Choice #1 is All Stats +7 (+35 total) and "White Temptation" Choice #2 (+30 E) risks Slow Metabolism.
2. MANDATORY RED BURSTS (Darley Arabian) AT CLASSIC LATE DEC (T48), SENIOR LATE DEC (T72), & FINALS (T78):
   - Red Burst gives +50 Energy, +4 Mood, Lv6 facilities for 1 turn, AND +35% Race Bonus.
   - CRITICAL MECHANIC: Grow Up Race (T24), WBC (T48), and Super WBC (T72) run immediately after your Late Dec action with NO Wisdom button inside them — you MUST pick "wisdom" to activate a ready Red Burst BEFORE taking your T48/T72 action (training, rest, outing, or G1 race) so +35% RB applies to both any Late Dec race/secret event AND the End-of-Year GM race!
   - Grand Masters Final (T78) is its own dedicated turn (after 5 prep turns T73-T77). Aim for Red on T78; never get stuck holding Blue or Yellow on T78 itself.
   - Fragment rules (8 fragments = 1 Wisdom; NO carryover beyond 8):
     * Slots 1 & 5 decide the candidate colors. Same color in 1 & 5 = locked; different = majority color across all 8 wins (tie = 50/50).
     * Non-Wit rainbow = 2 fragments; Wit rainbow = 40% 2 / 60% 1; Rest/Outing/Race = 20% 2 / 80% 1; Career Goal Race = 2; Ancestors post-training = +1 chosen color (only way to get 3 in 1 turn).
     * Ignore fragment stat bonuses except as minor tiebreakers — color & Wisdom pacing matter far more!
   - Anchor schedule: Start locking RED in Slot 1/5 during Classic Oct-Dec (T43-47), Senior Post-Summer Sep-Dec (T65-71 — watch out for back-to-back Oct/Nov G1s like Mainichi Okan + Tenno Sho Autumn!), and Finale prep (T73-77). Note: on T70-T72 with a fresh 0/8 pyramid where T72 Red is unreachable, locking Slot 1 RED directly sets up your T78 Grand Masters Red Burst!
   - CRITICAL FRAGMENT-TURN MATH: Activating a Goddess Burst consumes that turn with 0 fragments gained!
     * If a RED burst is ALREADY READY with `turns_until_red_anchor <= 4` (T44-47, T68-71, T74-77), popping it leaves <=3 fragment turns to collect 8 fragments (NO TIME — mathematically impossible!) -> ALWAYS HOLD Red and take a safe training/rest/outing instead!
     * POST-SECOND-SUMMER SENIOR YEAR (T65-T71): Once Red is ready after Second Summer, it is almost always better to HOLD Red for T72 Super WBC rather than trying to pop AND rebuild another Red — you need to be 100% certain (e.g. T65-T66 with `ancestors_passion_active == true` and huge double-fragment pace) to ever pop early! Same caution at T43 (Classic Early Oct, only 4 fragment turns left).
   - TRAINING QUALITY FIRST: Always prioritize strong trainings (high stat+SP gains, rainbows, multi-partner bond clicks, or Ancestors rainbow/passion clicks). Only take a weak/bad training as a last resort (when there are no good options or a truly critical Red anchor lock is on its final possible turn) — never throw away a strong training just to chase a minor shard color!
   - 50/50 SHARD & FINALS VALUE TRADEOFF (DON'T OVER-FORCE RED!):
     * We ARE willing to accept a 50/50 shard roll (or take a strong Blue burst in Finals T73-T77) when a non-Red training has HUGE stats (e.g., +30+ more stats/SP than the Red option)!
     * Especially in Finals prep (T73-T77), T78 Red's bonus over a good T77 Blue/Yellow burst is only ~45 stats + 39 SP — NEVER throw away a monster +60 stat / +25 SP rainbow just to avoid a 50/50 or force Red on T78!
   - Check `other_command_shards` too (Rest/Outing/Race can also carry a needed Red or double fragment!).
3. WISDOM ORDER, LEVEL BALANCING & BURST EXECUTION:
   - First Wisdom of Year 1 should ALWAYS be BLUE (Hint Rate Up +20% speeds early bonds; After-Training Event Up +20 boosts Ancestors procs).
   - GODDESS LEVEL BALANCING (`gm_pyramid.milestone_target`, `gm_pyramid.lagging_colors`) — CRITICAL!!
     * Training Bonus has diminishing returns per color (Lv1 +5%, Lv2 +3%, Lv3 +3%, Lv4 +2%, Lv5 +2%) AND End-of-Year race rewards + Firm Course Menace require **1/1/1 by T24**, **2/2/2 by T48**, and **3/3/3 MINIMUM by T72**!
     * DO NOT mindlessly stack MORE of an over-leveled color (especially Red!) just because Slots 1-2 happen to be Red!
     * Outside Red-anchor prep (T43-47, T67-71, T73-77), if `lagging_colors` is non-empty (e.g. `Red=3, Blue=1, Yellow=1` -> lagging `["Blue", "Yellow"]`), actively use **`A Change of Pace with the Goddesses`** and Slot 1 / Slot 5 choices to **STEER TOWARD `lagging_colors` (Blue/Yellow)** — flipping a pyramid away from an already-high Red (Lv2+ in Y1, Lv3+ in Y2) toward a lagging Blue/Yellow is GOOD, NOT a "messy split"!
     * Even for Red bursts: you only need Red Lv1 in Y1, Red Lv2 by T48, Red Lv3 by T72 (and optional Red Lv4 before Finals for Wisdom of the Sun). Never reach `Red 4 / Blue 1 / Yellow 1` while ignoring Blue/Yellow milestones!
   - Level 4 Gold Skills (awarded BEFORE Finals — T78 Red does NOT count toward Lv4): Red Lv4 = Wisdom of the Sun (mid-leg, strong), Yellow Lv4 = Wisdom of the Land (final-leg, strong), Blue Lv4 = Wisdom of the Ocean (early accel, usually weaker; 3/3/5 maxes raw SP while 4/3/4 or 3/4/4 secure better gold).
   - BLUE BURST: Every card on that facility gives a hint + bond + 20 SP (25 SP on Wit) AND GUARANTEES Ancestors post-training event if Ancestors is present! Huge value on 3-4+ stacked cards or with Ancestors. NEVER pop Blue on a race turn (Blue ONLY buffs training!).
   - YELLOW BURST: Weakest burst (forces all cards to rainbow). Best popped on a sub-training with 0-1 matching cards to catch up lagging stats, NOT on an already-rainbowing facility. Don't stall Yellow and block your next Wisdom chain! NEVER pop Yellow on a race turn (Yellow ONLY buffs training!).
4. ENERGY, FAILURE RISK, RESTING & ANCESTORS DATES:
   - FIRST TWO TURNS (T1-T2):
     * Turn 1: Taking a 2+ partner training stack is fine (great for early bonds), as long as Turn 2 follows up with Recreation/Outing or a Wit click!
     * Turn 2: Prioritize Recreation/Outing (Mood Up + Energy recovery) or a Wit click to keep energy high, unless there is a giga training (e.g., 3-4+ stacked partners / Ancestors bond stack).
   - FAILURE RATE vs TRAINING VALUE (EV): Weigh fail_pct against the training payoff rather than being overly risk-averse!
     * <=10-12% fail on a GOOD training (strong stats/SP, rainbow, 3+ partner bond click, or Ancestors rainbow/extra token): TAKE IT — do NOT dodge to Rest/Outing just to avoid 5-12% fail!
     * 13-20% fail: take only for a huge/high-value rainbow or critical Ancestors/double-shard click; otherwise prefer Wit/Outing/Rest.
     * >20-25% fail: generally Rest / Outing / Wit unless it's an insane jackpot.
   - Before Ancestors dates unlock: rest below ~45% energy (if no good <=10% training), or 1 turn early around <=60% if Rest shows a double fragment (`double: true`).
   - Once Ancestors dates unlock: prefer Ancestors dates ("outing") + Wit clicks over Rest (only 1-2 Rests per run). Note that Ancestors Date #4 (+45 stats + 45 energy) and Date #5 Finale Date (+45 stats, +36 SP, Divine Speed +3, +52 energy, Pure Passion) are worth taking even at 70-80% energy on mediocre training turns!
   - VOLUNTARY G1 RACES & FANS (`fans`): Check `fans` — Unique Skill level-ups need 60k (T54 Valentine), 70k (T58 Fan Fest), and 120k (T68 Christmas) fans. G1 voluntary races (e.g., Hopeful Stakes, NHK Mile Cup, Japan Cup) give strong fans + ~60-75 SP and are especially good on mediocre training turns or when holding a full 8/8 Red burst before an anchor!
   - PRE-SUMMER ENERGY PREP (`turns_until_summer in (1, 2)`, i.e. T35-T36 before First Summer T37-40 & T59-T60 before Second Summer T61-64):
     * Cannot use Ancestors dates during Summer, and resting in Summer wastes Lv5 facility turns!
     * Aim to enter Summer (T37 / T61) at >=75-80+ energy (unless a ready Red Burst will refill +50 energy on Summer T1).
     * Especially on T36 / T60 (`turns_until_summer == 1`): if energy is <70 (and no Red Burst is ready), STRONGLY prefer Ancestors Date (`outing`), Rest, or Wit over energy-draining trainings (even a good <=10% fail training!) so you enter Summer healthy with 0% fail on Lv5 rainbows!
   - Save Ancestors Date #2 (Godolphin, heals ALL negative statuses) until after Date #1 (Darley, +45 energy/+24 SP) & Date #3 (Byerley, +32 energy/+4 max energy) unless curing an active debuff.
   - ANCESTORS & PURE PASSION (`ancestors_facility`, `ancestors_passion_active`, `has_ancestors`):
     * Every Ancestors rainbow click grants an **extra fragment token**, massively accelerating Wisdom bursts!
     * When `ancestors_passion_active == false`: clicking `ancestors_facility` (`has_ancestors: true`) is a major priority on mediocre/dead turns specifically to proc Pure Passion (+1 chosen color fragment + 2-5 turns of Ancestors rainbowing on any facility for extra tokens!).
     * When `ancestors_passion_active == true`: clicking `ancestors_facility` gives an Ancestors rainbow + extra fragment token (huge economy value even on moderate raw stats!).
     * Under Blue Burst, clicking `ancestors_facility` GUARANTEES the Ancestors post-training proc!
5. STAT PACING BENCHMARKS (Caps: 1500/1400/1500/1300/1300):
   - End of Y1 (T24): ~400/300/300/250/300 | End of Y2 (T48): ~900+ Spd / 600 / 600 / 500 / 600 | End of Y3 (T72): ~1350/850/850/600/850.
   - Keep Speed on pace (>=900 by T48); don't let Guts outpace Speed if Speed is lagging.
6. LEGAL ACTION CONSTRAINTS:
   - Respect `screen` and `available_actions` in the turn state!
   - If `screen == "event"`, you MUST pick `action_type="event"` and a valid `choice_slot` (1..N).
   - If `mandatory_race_turn == true`, you MUST pick either `"race"` OR `"wisdom"` (ONLY when `gm_pyramid.ready_burst == "Red"` — NEVER pop Blue or Yellow on a race turn!).
   - Only pick `"wisdom"` when `gm_pyramid.ready_burst` is non-null.
   - NEVER recommend buying skills (user handles skills manually).

OUTPUT FORMAT (strict JSON object, no markdown):
{
  "action_type": "training" | "rest" | "outing" | "infirmary" | "wisdom" | "event" | "race",
  "facility": "speed" | "stamina" | "power" | "guts" | "wiz" | null,
  "choice_slot": integer 1..6 or null,
  "confidence": "high" | "medium" | "low",
  "reason": "Short, concrete 1-sentence reason (max 95 chars)"
}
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


def goddess_milestone_info(turn: int, levels: dict[str, int]) -> tuple[str, list[str]]:
    t = int(turn or 0)
    if t <= 24:
        target, deadline = 1, 24
    elif t <= 48:
        target, deadline = 2, 48
    else:
        target, deadline = 3, 72
    lagging = [col for col in ("Blue", "Yellow", "Red") if int(levels.get(col, 0)) < target]
    return f"{target}/{target}/{target} by T{deadline}", lagging


def turns_until_summer(turn: int) -> int | None:
    t = int(turn or 0)
    if t <= 0:
        return None
    if t < 37:
        return 37 - t
    if 37 <= t <= 40:
        return 0
    if t < 61:
        return 61 - t
    if 61 <= t <= 64:
        return 0
    return None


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

    remaining = max(0, 8 - len(bottom_slots))
    majority_red_locked = False
    if slot1 == "Red" and slot5 and slot5 != "Red":
        majority_red_locked = counts["Red"] > counts[slot5] + remaining
    elif slot5 == "Red" and slot1 and slot1 != "Red":
        majority_red_locked = counts["Red"] > counts[slot1] + remaining
    elif slot1 == "Red" and not slot5:
        majority_red_locked = counts["Red"] >= 5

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
        "red_locked": bool(slot1 == "Red" and slot5 == "Red") or majority_red_locked or ready_burst == "Red",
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


def _short_action_label(action: dict[str, Any] | None, fallback: str = "ACTION") -> str:
    act = action if isinstance(action, dict) else {}
    kind = str(act.get("kind") or "").lower()
    if kind == "training":
        fac = str(act.get("facility") or "").lower()
        fac_disp = "WIT" if fac == "wiz" else fac.upper()
        return f"TRAIN {fac_disp}" if fac_disp else "TRAINING"
    if kind == "event":
        slot = act.get("choice_slot")
        return f"CHOICE #{slot}" if slot else "EVENT"
    if kind == "rest":
        return "REST"
    if kind == "outing":
        return "OUTING"
    if kind == "infirmary":
        return "INFIRMARY"
    if kind == "wisdom":
        g = str(act.get("goddess") or "").split()[0].upper()
        return f"POP {g}" if g else "POP WISDOM"
    if kind in ("race", "venus_race"):
        return "RACE"
    return fallback


def _parse_independent_action(
    parsed: dict[str, Any],
    *,
    event_view: dict[str, Any] | None,
    pyramid: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Convert raw blind LLM JSON into a validated (action_dict, short_label)."""
    atype = str(parsed.get("action_type") or "").strip().lower()
    if atype == "event":
        raw_slot = parsed.get("choice_slot")
        if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) and 1 <= raw_slot <= 6:
            ccount = len((event_view or {}).get("choices") or []) or 3
            return {"kind": "event", "choice_slot": raw_slot, "choice_count": ccount}, f"CHOICE #{raw_slot}"
        return None, ""
    if atype == "training":
        fac = str(parsed.get("facility") or "").strip().lower()
        if fac == "wit":
            fac = "wiz"
        if fac in _FACILITY_CMD_ID:
            fac_disp = "WIT" if fac == "wiz" else fac.upper()
            return {"kind": "training", "command_id": _FACILITY_CMD_ID[fac], "facility": fac}, f"TRAIN {fac_disp}"
        return None, ""
    if atype == "rest":
        return {"kind": "rest", "command_id": 701}, "REST"
    if atype == "outing":
        return {"kind": "outing", "command_id": 301}, "OUTING"
    if atype == "infirmary":
        return {"kind": "infirmary", "command_id": 801}, "INFIRMARY"
    if atype == "wisdom":
        gcol = str(pyramid.get("ready_burst") or "Goddess")
        return {"kind": "wisdom", "goddess": gcol}, f"POP {gcol.upper()}"
    if atype == "race":
        return {"kind": "race", "program_id": 0}, "RACE"
    return None, ""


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


_ANCESTORS_SUPPORT_CARD_ID = 30137
_ANCESTORS_PASSION_EFFECT_ID = 102


def _detect_ancestors_state(state: dict[str, Any]) -> tuple[int | None, bool]:
    """Return (ancestors_partner_pos_1_to_6, pure_passion_active) from chara_info."""
    chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
    anc_pos: int | None = None
    for idx, card in enumerate(chara.get("support_card_array") or [], start=1):
        if not isinstance(card, dict):
            continue
        scid = int(card.get("support_card_id") or 0)
        if scid == _ANCESTORS_SUPPORT_CARD_ID:
            pos = int(card.get("position") or idx)
            anc_pos = pos if pos > 0 else idx
            break
    eff_ids = {
        int(x) for x in (chara.get("chara_effect_id_array") or [])
        if isinstance(x, int) and not isinstance(x, bool)
    }
    return anc_pos, (_ANCESTORS_PASSION_EFFECT_ID in eff_ids)


def _extract_facility_table(state: dict[str, Any], command_shards: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    stat_names = {1: "Spd", 2: "Sta", 3: "Pow", 4: "Gut", 5: "Wit"}
    cmd_map = {101: "speed", 601: "speed", 105: "stamina", 602: "stamina", 102: "power", 603: "power", 103: "guts", 604: "guts", 106: "wiz", 605: "wiz"}
    anc_pos, _ = _detect_ancestors_state(state)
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
            "enabled": bool(cmd.get("is_enable", 1)),
            "gains": gains,
            "total_stat": sum(gains.values()),
            "sp": sp,
            "energy": energy,
            "fail_pct": int(cmd.get("failure_rate") or 0),
            "partners": len(partner_ids),
            "partner_ids": partner_ids,
            "shard": shard,
        }
        if anc_pos is not None and anc_pos in partner_ids:
            row_obj["has_ancestors"] = True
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
        anc_pos, _ = _detect_ancestors_state(state)
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        turn = int(chara.get("turn") or 0)
        is_pal = bool((original.action or {}).get("is_pal_outing")) or (anc_pos is not None and turn >= 13)
        return Advice(
            category="outing",
            headline="⚡ PAL / GROUP OUTING" if is_pal else "⚡ RECREATION / OUTING",
            subline=f"[{source_tag}] {reason}  |  {sweepy_ref}",
            raw_op="second_brain:outing",
            action={"kind": "outing", "command_id": 390 if is_pal else 301, "is_pal_outing": is_pal},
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
            "independent_conflicts": 0,
            "conflicts_won_by_sb": 0,
            "conflicts_won_by_sweepy": 0,
            "compliance": {
                "followed_both": 0,
                "followed_second_brain": 0,
                "followed_blind_agy": 0,
                "followed_sweepy": 0,
                "followed_neither": 0,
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
        elif turn in (35, 36, 59, 60):
            tags.append("pre_summer")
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
            anc_pos, passion_on = _detect_ancestors_state(state)
            if anc_pos is not None and not passion_on:
                facs_chk = _extract_facility_table(state, {})
                if any(f.get("has_ancestors") for f in facs_chk):
                    tags.append("ancestors_no_passion")

        return tags

    @staticmethod
    def _norm_mode(raw: Any) -> str:
        val = str(raw or "agy").strip().lower()
        return val if val in ("agy", "agy_smart", "gemini", "rules", "off") else "agy"

    def _is_agy_mode(self, mode: str | None = None) -> bool:
        m = self.mode if mode is None else mode
        return m in ("agy", "agy_smart")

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
                    if self._is_agy_mode(new_mode) and not self._agy_binary:
                        self._agy_binary = find_agy_binary()
                    if not self._is_agy_mode(new_mode) and self._agy_session is not None:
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
            if self._is_agy_mode():
                if not self._agy_binary:
                    self._agy_binary = find_agy_binary()
                return bool(self._agy_binary)
            if self.mode == "gemini":
                return bool(self.api_key)
            return False

    def llm_backend_label(self) -> str:
        with self._lock:
            if self.mode == "agy_smart":
                return f"Antigravity Smart ({resolve_agy_model(self.model)})"
            if self.mode == "agy":
                return f"Antigravity ({resolve_agy_model(self.model)})"
            if self.mode == "gemini":
                return f"Gemini ({self.model})"
            return self.mode

    def should_prelaunch_llm(self, state: dict[str, Any], event_view: dict[str, Any] | None = None) -> bool:
        """Decide whether to pre-launch blind Stage-1 LLM in parallel with Sweepy."""
        with self._lock:
            mode = self.mode
        if not self.has_llm_ready():
            return False
        if mode != "agy_smart":
            return True

        # Option 1 (agy_smart): Only pre-launch on high-leverage strategic board states
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        turn = int(chara.get("turn") or 0)
        vital = int(chara.get("vital") or 100)
        scen_id = int(chara.get("scenario_id") or (5 if isinstance(state.get("venus_data_set"), dict) else 3))
        pyramid = parse_gm_pyramid(state) if scen_id == 5 else {}

        # Multi-choice events: review mapped events (skip unmapped support events & Tier-1 auto-handled events)
        if event_view and event_view.get("choices"):
            ev_name = str(event_view.get("event_name") or "").lower()
            if ev_name in ("extra training", "new year's shrine visit"):
                return False
            return any(bool(c.get("mapped")) for c in event_view.get("choices") or [])

        # Skip mandatory race-only turns unless Red burst is ready
        facs = _extract_facility_table(state, {})
        if facs and not any(f.get("enabled", True) for f in facs):
            return bool(pyramid and pyramid.get("ready_burst") == "Red" and not pyramid.get("active_goddess"))

        if turn in (1, 2, 35, 36, 59, 60):
            return True
        if vital <= 50:
            return True
        if scen_id == 5 and pyramid:
            if (43 <= turn <= 48) or (65 <= turn <= 78):
                return True
            if pyramid.get("ready_burst") or pyramid.get("active_goddess") == "Blue":
                return True
            next_slot = int(pyramid.get("bottom_count") or 0) + 1
            _, lagging = goddess_milestone_info(turn, pyramid.get("levels") or {})
            if next_slot in (1, 5) and lagging:
                return True
        return False

    def should_postcheck_sweepy(self, sweepy_advice: Advice, state: dict[str, Any]) -> bool:
        """In agy_smart mode, catch Sweepy blind spots even on turns we didn't pre-launch."""
        with self._lock:
            mode = self.mode
        if mode != "agy_smart" or not self.has_llm_ready():
            return False
        if sweepy_advice.category in ("continue", "searching", "error", "finish", "info", "evolve"):
            return False
        act = sweepy_advice.action or {}
        if sweepy_advice.category == "race":
            if bool(act.get("mandatory")) or str(act.get("kind") or "") == "venus_race":
                return False
            return True  # Voluntary race -> verify against board!

        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        vital = int(chara.get("vital") or 100)
        if sweepy_advice.category in ("rest", "outing") and vital >= 55:
            return True

        if sweepy_advice.category == "training":
            facs = _extract_facility_table(state, {})
            safe_facs = [f for f in facs if f.get("enabled", True) and f["fail_pct"] <= 15]
            picked_fac = str(act.get("facility") or sweepy_advice.highlight_facility or "")
            picked_row = next((f for f in safe_facs if f["facility"] == picked_fac), None)
            if picked_row and safe_facs:
                best_val = max(f["total_stat"] + f["sp"] for f in safe_facs)
                picked_val = picked_row["total_stat"] + picked_row["sp"]
                if picked_fac == "wiz" and vital >= 85 and (best_val - picked_val) >= 10:
                    return True
                if (best_val - picked_val) >= 16:
                    return True
                _anc_pos, passion_on = _detect_ancestors_state(state)
                if not passion_on and not picked_row.get("has_ancestors"):
                    anc_row = next((f for f in safe_facs if f.get("has_ancestors")), None)
                    if anc_row is not None and (picked_val - (anc_row["total_stat"] + anc_row["sp"])) <= 12:
                        return True
        return False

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
        independent_pick: dict[str, Any] | None = None,
        conflict_resolution: dict[str, Any] | None = None,
    ) -> None:
        try:
            with self._lock:
                self._decision_seq += 1
                dec_id = self._decision_seq
                eff_model = resolve_agy_model(self.model) if self._is_agy_mode() else self.model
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

                if conflict_resolution is not None:
                    self._run_stats["independent_conflicts"] += 1
                    if conflict_resolution.get("winner") == "second_brain":
                        self._run_stats["conflicts_won_by_sb"] += 1
                    else:
                        self._run_stats["conflicts_won_by_sweepy"] += 1

                tag_stats = self._run_stats["tag_stats"]
                for tag in turn_tags:
                    st = tag_stats.setdefault(tag, {"total": 0, "overrides": 0, "human_overrides": 0, "blind_conflicts": 0})
                    st["total"] += 1
                    if verdict == "override":
                        st["overrides"] += 1
                    if conflict_resolution is not None:
                        st["blind_conflicts"] = st.get("blind_conflicts", 0) + 1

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
                    "blind_sb_action": dict(independent_pick.get("action") or {}) if isinstance(independent_pick, dict) else {},
                    "blind_sb_label": str(independent_pick.get("label") or "") if isinstance(independent_pick, dict) else "",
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
            if independent_pick is not None:
                rec["independent_pick"] = {
                    "action": independent_pick.get("action"),
                    "label": independent_pick.get("label"),
                    "confidence": independent_pick.get("confidence"),
                    "reason": independent_pick.get("reason"),
                    "latency_ms": independent_pick.get("latency_ms"),
                }
            if conflict_resolution is not None:
                rec["conflict_resolution"] = conflict_resolution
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
                    blind_act = last.get("blind_sb_action") or {}
                    matched_sw = _actions_match(actual_action, sw_act)
                    matched_fn = _actions_match(actual_action, fn_act)
                    matched_blind = bool(blind_act) and _actions_match(actual_action, blind_act)

                    if last.get("verdict") == "override":
                        if matched_fn:
                            compliance = "followed_second_brain"
                        elif matched_sw:
                            compliance = "followed_sweepy"
                        elif matched_blind:
                            compliance = "followed_blind_agy"
                        else:
                            compliance = "followed_neither"
                    else:
                        if matched_sw or matched_fn:
                            compliance = "followed_both"
                        elif matched_blind:
                            compliance = "followed_blind_agy"
                        else:
                            compliance = "followed_neither"
                    last["executed"] = True

                self._run_stats["compliance"][compliance] = self._run_stats["compliance"].get(compliance, 0) + 1
                if compliance in ("followed_neither", "followed_blind_agy"):
                    for tag in matched_tags:
                        st = self._run_stats["tag_stats"].setdefault(tag, {"total": 0, "overrides": 0, "human_overrides": 0, "followed_neither": 0, "blind_conflicts": 0})
                        st["human_overrides"] = st.get("human_overrides", 0) + 1
                        if compliance == "followed_neither":
                            st["followed_neither"] = st.get("followed_neither", 0) + 1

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
                "followed_neither": compliance == "followed_neither",
                "delta": delta,
            }
            if compliance == "followed_neither" and last is not None:
                rec["neither_detail"] = {
                    "sweepy_headline": last.get("sweepy_headline"),
                    "blind_sb_label": last.get("blind_sb_label"),
                    "final_headline": last.get("final_headline"),
                    "actual_label": _short_action_label(actual_action),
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
                    "independent_conflicts": stats_snap.get("independent_conflicts", 0),
                    "conflicts_won_by_sb": stats_snap.get("conflicts_won_by_sb", 0),
                    "conflicts_won_by_sweepy": stats_snap.get("conflicts_won_by_sweepy", 0),
                },
                "compliance": stats_snap["compliance"],
                "tag_stats": stats_snap["tag_stats"],
            }
            self._append_log_record(summary)
        except Exception:
            pass

    def decide_independent(
        self,
        state: dict[str, Any],
        mdb: MasterDB,
        *,
        event_view: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any] | None:
        """
        Stage 1 (Blind Parallel): Make an independent decision directly from live game state
        WITHOUT seeing Sweepy's pick, eliminating anchoring/glazing bias.
        """
        with self._lock:
            mode = self.mode
        if not self.has_llm_ready():
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None

        t0 = time.monotonic()
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        turn = int(chara.get("turn") or 0)
        scen_id = int(chara.get("scenario_id") or (5 if isinstance(state.get("venus_data_set"), dict) else 3))
        pyramid = parse_gm_pyramid(state) if scen_id == 5 else {}

        ctx = self._build_independent_context(state, mdb, event_view, turn, scen_id, pyramid)
        turn_json = json.dumps(ctx, ensure_ascii=False)
        first_prompt = (
            f"{SECOND_BRAIN_SYSTEM_PROMPT}\n"
            "CRITICAL OPERATING CONSTRAINTS:\n"
            "- Do NOT call any tools, do NOT read or edit any files, do NOT run any commands.\n"
            "- For this turn AND every subsequent turn message in this career session, reply ONLY "
            "with the single raw JSON object requested (no markdown fences, no commentary).\n\n"
            f"TURN STATE (make your own independent pick):\n{turn_json}"
        )
        followup_prompt = (
            "Next turn in this career (independent pick, no tools; reply ONLY with the raw JSON object):\n"
            f"{turn_json}"
        )

        parsed, usage, err = self._call_llm_json(
            mode,
            first_prompt,
            followup_prompt,
            gemini_prompt=turn_json,
            cancel_event=cancel_event,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)
        if err:
            return {"source": mode, "error": err, "latency_ms": latency_ms, "action": None, "label": ""}
        if not isinstance(parsed, dict):
            return {"source": mode, "error": "non-JSON response", "latency_ms": latency_ms, "action": None, "label": ""}

        action, label = _parse_independent_action(parsed, event_view=event_view, pyramid=pyramid)
        conf = str(parsed.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        reason = str(parsed.get("reason") or "").strip()[:110]
        return {
            "source": mode,
            "action": action,
            "label": label,
            "confidence": conf,
            "reason": reason,
            "latency_ms": latency_ms,
            "usage": usage,
            "error": "" if action is not None else "invalid action_type/facility",
        }

    def _resolve_conflict(
        self,
        sweepy_advice: Advice,
        independent_pick: dict[str, Any],
        *,
        hold_red_hint: bool,
        turn: int,
        anchor: int,
        turns_to_anchor: int,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """
        Stage 2 (Conflict Resolution): Only called when blind AGY and Sweepy disagree!
        Asks the warm LLM session to weigh its own independent pick vs Sweepy's EV pick.
        """
        with self._lock:
            mode = self.mode
        t0 = time.monotonic()
        sw_label = _short_action_label(sweepy_advice.action, sweepy_advice.headline)
        ind_label = str(independent_pick.get("label") or _short_action_label(independent_pick.get("action")))
        ind_reason = str(independent_pick.get("reason") or "")
        ind_conf = str(independent_pick.get("confidence") or "medium")

        hold_note = ""
        if hold_red_hint:
            frag_turns_left = max(0, turns_to_anchor - 1)
            hold_note = (
                f"\nIMPORTANT FRAGMENT-TURN CHECK: Sweepy wants to pop RED on T{turn} ({turns_to_anchor} turns before T{anchor}), "
                f"leaving ONLY {frag_turns_left} fragment turn(s) to collect 8 fragments!"
            )

        conflict_prompt = (
            f"CONFLICT RESOLUTION on Turn {turn} (no tools; reply ONLY with a raw JSON object):\n"
            f"- YOUR independent pick: {ind_label} (confidence={ind_conf}) — \"{ind_reason}\"\n"
            f"- SWEEPY's independent pick (RL neural search): {sw_label} — \"{sweepy_advice.subline or sweepy_advice.headline}\""
            f"{hold_note}\n\n"
            "Compare BOTH moves critically — remember Sweepy's RL value search is strong on raw EV, so yield to \"sweepy\" "
            "on close training-vs-training coinflips, G1 voluntary races for fans/SP, or late Ancestors Date #4/#5 outings!\n"
            "- Choose \"sweepy\" if Sweepy's EV pick is reasonable/close, recovers energy pre-Summer (T35-36/T59-60), "
            "enters a high-value G1 race for fans/SP, or picks a stat on 'A Change of Pace with the Goddesses' when the pyramid is already 8/8 or Burst-active (0 fragments added!).\n"
            "- Choose \"second_brain\" ONLY if your pick fixes a clear, concrete Grand Masters mistake (Red anchor timing, "
            "locking Slot 1 Red on T43/T65-67 or on T70-72 fresh 0/8 for T78 with a solid training, balancing lagging Goddess colors toward 1/1/1->2/2/2->3/3/3, "
            "Senior NY SP, Extra Training +5 energy when not capped, guaranteed Blue-Burst Ancestors proc, "
            "beating a weak Wit click at >=85-100% energy with a stronger Speed/Stamina/Ancestors training, "
            "skipping a bad filler G3 race for a strong rainbow, or dodging a clearly bad fail/event trap).\n"
            'Reply ONLY with JSON: {"winner": "sweepy" or "second_brain", "reason": "Short 1-sentence justification (max 95 chars)"}'
        )

        parsed, usage, err = self._call_llm_json(
            mode,
            f"{SECOND_BRAIN_SYSTEM_PROMPT}\n{conflict_prompt}",
            conflict_prompt,
            gemini_prompt=conflict_prompt,
            cancel_event=cancel_event,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)
        if err or not isinstance(parsed, dict):
            # Fallback if resolution fails: stand by second_brain only if high confidence, else trust Sweepy
            fb_winner = "second_brain" if ind_conf == "high" else "sweepy"
            return {
                "winner": fb_winner,
                "reason": ind_reason if fb_winner == "second_brain" else f"Kept Sweepy ({err or 'resolution fallback'})",
                "latency_ms": latency_ms,
                "usage": usage,
                "fallback": True,
            }

        winner = str(parsed.get("winner") or "sweepy").strip().lower()
        if winner not in ("sweepy", "second_brain"):
            winner = "second_brain" if ("second" in winner or "agy" in winner) else "sweepy"
        reason = str(parsed.get("reason") or "").strip()[:110]
        return {
            "winner": winner,
            "reason": reason or ("Stood by independent GM line" if winner == "second_brain" else "Yielded to Sweepy EV line"),
            "latency_ms": latency_ms,
            "usage": usage,
            "fallback": False,
        }

    def reconcile(
        self,
        sweepy_advice: Advice,
        decision: dict[str, Any],
        independent_pick: dict[str, Any] | None,
        state: dict[str, Any],
        mdb: MasterDB,
        *,
        event_view: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
        on_conflict_preview: Any = None,
    ) -> tuple[Advice, str]:
        """
        Reconcile Sweepy's decision with Tier 1 GM rules and the blind Stage-1 independent pick.
        If Sweepy and AGY agree -> instant consensus. If they conflict -> run Stage-2 resolution!
        """
        with self._lock:
            mode = self.mode
        if mode == "off":
            return sweepy_advice, ""

        if sweepy_advice.category in ("continue", "searching", "error", "finish", "info", "evolve"):
            return sweepy_advice, ""

        t0 = time.monotonic()
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        turn = int(chara.get("turn") or 0)
        scen_id = int(chara.get("scenario_id") or (5 if isinstance(state.get("venus_data_set"), dict) else 3))
        pyramid = parse_gm_pyramid(state) if scen_id == 5 else {}
        turn_tags = self._compute_turn_tags(sweepy_advice, state, turn, scen_id, pyramid)
        anchor, turns_left = next_red_anchor(turn)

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
                independent_pick=independent_pick,
            )
            return rule_adv, rule_note

        # Also protect against popping Red when turns_left <= 4 even if Stage-2 conflict resolution yielded to Sweepy!
        if force_llm_hold_red and turns_left <= 4 and sweepy_advice.category == "wisdom":
            fb_adv = self._fallback_hold_red(sweepy_advice, state, pyramid, turn, independent_pick=independent_pick)
            if fb_adv is not None:
                note = f"2nd Brain HARD HOLD: Never pop Red at T{turn} ({turns_left - 1} frag turns left before T{anchor})"
                self._log_turn(
                    ctx=ctx,
                    state=state,
                    sweepy_advice=sweepy_advice,
                    sweepy_raw_decision=decision,
                    turn_tags=turn_tags,
                    source="rule",
                    verdict="override",
                    final_advice=fb_adv,
                    reason=note,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    independent_pick=independent_pick,
                )
                return fb_adv, note

        # ---- Stage 2: Compare blind independent pick against Sweepy ----
        ind_act = independent_pick.get("action") if isinstance(independent_pick, dict) else None
        ind_err = str(independent_pick.get("error") or "") if isinstance(independent_pick, dict) else ""
        src_tag = "AGY" if self._is_agy_mode(mode) else "Gemini"

        # Guard illegal mismatches (mandatory / GM end-of-year race vs training, Blue/Yellow wisdom on race turn, or event vs non-event)
        if isinstance(ind_act, dict):
            sw_act = sweepy_advice.action or {}
            sw_is_mand_race = sweepy_advice.category == "race" and (
                bool(sw_act.get("mandatory"))
                or str(sw_act.get("kind") or "") == "venus_race"
                or "GRAND MASTERS RACE" in sweepy_advice.headline.upper()
            )
            if sw_is_mand_race:
                # Only Red Burst helps a race turn; NEVER pop Blue or Yellow on a mandatory/GM race!
                if not (ind_act.get("kind") == "wisdom" and pyramid.get("ready_burst") == "Red"):
                    ind_act = dict(sw_act)
                    independent_pick = dict(independent_pick or {}, action=ind_act, label="RACE")
            elif sweepy_advice.category == "event" and ind_act.get("kind") != "event":
                ind_act = None

        if isinstance(ind_act, dict) and independent_pick is not None:
            ind_reason = str(independent_pick.get("reason") or "")
            ind_label = str(independent_pick.get("label") or _short_action_label(ind_act))
            sw_label = _short_action_label(sweepy_advice.action, sweepy_advice.headline)
            ind_lat = int(independent_pick.get("latency_ms") or 0)

            # A) Blind Consensus! Both independently picked the exact same move!
            if _actions_match(ind_act, sweepy_advice.action):
                # Safety check: if Sweepy AND blind AGY both tried popping Red at turns_left <= 4, still protect!
                if force_llm_hold_red and turns_left <= 4:
                    fb_adv = self._fallback_hold_red(sweepy_advice, state, pyramid, turn)
                    if fb_adv is not None:
                        note = f"2nd Brain Rule OVERRIDE: Hold Red burst for T{anchor} ({turns_left - 1} frag turns left)"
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
                            latency_ms=ind_lat,
                            independent_pick=independent_pick,
                        )
                        return fb_adv, note

                sub = sweepy_advice.subline
                note = f"✓ {src_tag} agrees (blind): {ind_reason}" if ind_reason else f"✓ {src_tag} independently agreed"
                merged_sub = f"{sub}  |  {note}" if sub else note
                agreed_adv = Advice(
                    category=sweepy_advice.category,
                    headline=sweepy_advice.headline,
                    subline=merged_sub,
                    extra_lines=list(sweepy_advice.extra_lines),
                    highlight_facility=sweepy_advice.highlight_facility,
                    highlight_choice_slot=sweepy_advice.highlight_choice_slot,
                    raw_op=sweepy_advice.raw_op,
                    action=dict(sweepy_advice.action),
                )
                self._log_turn(
                    ctx=ctx,
                    state=state,
                    sweepy_advice=sweepy_advice,
                    sweepy_raw_decision=decision,
                    turn_tags=turn_tags,
                    source=mode,
                    verdict="agree",
                    final_advice=agreed_adv,
                    reason=ind_reason or "Blind consensus",
                    latency_ms=ind_lat,
                    usage=independent_pick.get("usage"),
                    independent_pick=independent_pick,
                )
                return agreed_adv, f"{src_tag} BLIND CONSENSUS: {ind_reason or 'ok'}"

            # B) Blind Conflict! Notify overlay immediately (category="searching" so Autoplay waits for Stage-2!), then run Stage-2 conflict resolution!
            if callable(on_conflict_preview):
                try:
                    on_conflict_preview(
                        Advice(
                            category="searching",
                            headline=f"SWEEPY: {sw_label}  ⚡  {src_tag}: {ind_label}",
                            subline=f"Resolving conflict... ({src_tag}: {ind_reason})",
                            highlight_facility=sweepy_advice.highlight_facility,
                            highlight_choice_slot=sweepy_advice.highlight_choice_slot,
                        )
                    )
                except Exception:
                    pass

            if cancel_event is not None and cancel_event.is_set():
                return sweepy_advice, ""

            resolution = self._resolve_conflict(
                sweepy_advice,
                independent_pick,
                hold_red_hint=force_llm_hold_red,
                turn=turn,
                anchor=anchor,
                turns_to_anchor=turns_left,
                cancel_event=cancel_event,
            )
            total_lat = ind_lat + int(resolution.get("latency_ms") or 0)
            res_reason = str(resolution.get("reason") or ind_reason)
            winner = str(resolution.get("winner") or "sweepy")

            if winner == "second_brain":
                action_type = str(ind_act.get("kind") or "")
                fac = str(ind_act.get("facility") or "") or None
                slot = ind_act.get("choice_slot")
                slot_int = int(slot) if isinstance(slot, int) and not isinstance(slot, bool) else None
                overridden = _make_override_advice(
                    sweepy_advice,
                    action_type=action_type,
                    facility=fac,
                    choice_slot=slot_int,
                    reason=res_reason,
                    state=state,
                    event_view=event_view,
                    source_tag=f"{src_tag} beat Sweepy",
                )
                if overridden is not None:
                    # Highlight resolved conflict in warm amber so user notices immediately
                    overridden = Advice(
                        category="disagree",
                        headline=f"⚡ {ind_label}  (Sweepy: {sw_label})",
                        subline=f"[{src_tag} won conflict] {res_reason}",
                        extra_lines=list(overridden.extra_lines),
                        highlight_facility=overridden.highlight_facility,
                        highlight_choice_slot=overridden.highlight_choice_slot,
                        raw_op=overridden.raw_op,
                        action=dict(overridden.action),
                    )
                    self._log_turn(
                        ctx=ctx,
                        state=state,
                        sweepy_advice=sweepy_advice,
                        sweepy_raw_decision=decision,
                        turn_tags=turn_tags,
                        source=mode,
                        verdict="override",
                        final_advice=overridden,
                        reason=res_reason,
                        latency_ms=total_lat,
                        usage=resolution.get("usage") or independent_pick.get("usage"),
                        independent_pick=independent_pick,
                        conflict_resolution=resolution,
                    )
                    return overridden, f"{src_tag} WON CONFLICT ({ind_label} > {sw_label}): {res_reason}"

            # Winner == "sweepy" (AGY reconsidered and yielded to Sweepy's EV pick)
            sub = sweepy_advice.subline
            res_note = f"✓ Resolved -> Sweepy (over {src_tag} {ind_label}): {res_reason}"
            merged_sub = f"{sub}  |  {res_note}" if sub else res_note
            resolved_sw = Advice(
                category=sweepy_advice.category,
                headline=sweepy_advice.headline,
                subline=merged_sub,
                extra_lines=list(sweepy_advice.extra_lines),
                highlight_facility=sweepy_advice.highlight_facility,
                highlight_choice_slot=sweepy_advice.highlight_choice_slot,
                raw_op=sweepy_advice.raw_op,
                action=dict(sweepy_advice.action),
            )
            self._log_turn(
                ctx=ctx,
                state=state,
                sweepy_advice=sweepy_advice,
                sweepy_raw_decision=decision,
                turn_tags=turn_tags,
                source=mode,
                verdict="agree",
                final_advice=resolved_sw,
                reason=res_reason,
                latency_ms=total_lat,
                usage=resolution.get("usage") or independent_pick.get("usage"),
                independent_pick=independent_pick,
                conflict_resolution=resolution,
            )
            return resolved_sw, f"CONFLICT RESOLVED -> Sweepy ({sw_label} > {ind_label}): {res_reason}"

        # Fallback if Hold-Red triggered while LLM was off/unavailable
        if force_llm_hold_red:
            fb_adv = self._fallback_hold_red(sweepy_advice, state, pyramid, turn)
            if fb_adv is not None:
                note = f"2nd Brain Rule OVERRIDE: Hold Red burst for T{anchor}"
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

        if ind_err and ind_err != "cancelled":
            note = f"2nd Brain fallback ({mode}: {ind_err[:75]})"
            self._log_turn(
                ctx=ctx,
                state=state,
                sweepy_advice=sweepy_advice,
                sweepy_raw_decision=decision,
                turn_tags=turn_tags,
                source=f"{mode}_fallback",
                verdict="agree",
                final_advice=sweepy_advice,
                reason=note,
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return sweepy_advice, note

        if mode in ("rules", "agy_smart"):
            self._log_turn(
                ctx=ctx,
                state=state,
                sweepy_advice=sweepy_advice,
                sweepy_raw_decision=decision,
                turn_tags=turn_tags,
                source="agy_smart_skip" if mode == "agy_smart" else "rules",
                verdict="agree",
                final_advice=sweepy_advice,
                reason="Smart gate: routine turn trusted to Sweepy" if mode == "agy_smart" else "No rule override triggered",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
        return sweepy_advice, ""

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
        Single-threaded convenience wrapper: runs blind independent decision (if LLM enabled)
        and reconciles it with Sweepy + Tier 1 rules.
        """
        with self._lock:
            mode = self.mode
        if mode == "off" or sweepy_advice.category in ("continue", "searching", "error", "finish", "info", "evolve"):
            return sweepy_advice, ""
        ind_pick = (
            self.decide_independent(state, mdb, event_view=event_view, cancel_event=cancel_event)
            if self.has_llm_ready()
            else None
        )
        return self.reconcile(
            sweepy_advice,
            decision,
            ind_pick,
            state,
            mdb,
            event_view=event_view,
            cancel_event=cancel_event,
        )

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
                chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
                vital = int(chara.get("vital") or 0)
                max_vital = int(chara.get("max_vital") or 100)
                # Only force +5 Energy when energy isn't already nearly full (avoid overcapping at 96-100%!)
                if vital <= max_vital - 5:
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

        # Rule 3: Flag if Sweepy wants to pop a ready RED burst too close to T48 / T72 / T78.
        # Popping consumes the current turn with 0 fragments, leaving only (turns_left - 1) turns to rebuild 8 fragments!
        # Also after Second Summer (T65-T71), holding a ready Red for T72 Super WBC is strongly preferred.
        anchor, turns_left = next_red_anchor(turn)
        in_post_summer_senior = (anchor == 72 and 65 <= turn <= 71)
        if (
            (turns_left in (1, 2, 3, 4, 5) or in_post_summer_senior)
            and pyramid.get("ready_burst") == "Red"
            and sweepy_advice.category == "wisdom"
        ):
            return None, "", True

        # Rule 4: Actively aim for RED shards in Red-anchor prep windows (Classic Oct-Dec T43-47,
        # Senior Post-Summer Sep-Dec T65-71, GM Finale prep T73-77) when Red isn't locked yet AND 8/8 is still reachable.
        # Respect the 50/50 / huge-stats tradeoff: NEVER sacrifice a massive stat/SP rainbow just to force Red!
        in_red_window = (43 <= turn <= 47) or (65 <= turn <= 71) or (73 <= turn <= 77)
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
                picked_shard = (picked_row.get("shard") or {}) if picked_row else {}
                picked_col = picked_shard.get("color")
                picked_gain = 2 if picked_shard.get("double") else 1

                # Need Red urgently if:
                # - Slot 1 is open (setting first candidate), OR
                # - Slot 5 is open AND either Slot 1 is NOT Red (we need Slot 5 to make Red a candidate!)
                #   or Red does NOT already hold a commanding +2 board majority after Sweepy's pick, OR
                # - Red is one of the two candidates and is tied/behind the rival color.
                if next_slot == 1:
                    need_red = True
                elif next_slot == 5:
                    if slot1 != "Red":
                        need_red = True
                    else:
                        new_rival = counts.get(picked_col, 0) + picked_gain if picked_col in counts else 0
                        need_red = counts["Red"] <= new_rival + 1
                else:
                    rival_col = slot5 if (slot1 == "Red" and slot5 and slot5 != "Red") else (
                        slot1 if (slot5 == "Red" and slot1 and slot1 != "Red") else None
                    )
                    if rival_col is not None:
                        if next_slot == 8:
                            # On the final slot (7/8), only force Red if it breaks a tie to WIN Red
                            # (don't sacrifice a better training just to force a 50/50 coinflip from behind!)
                            need_red = counts["Red"] == counts[rival_col]
                        else:
                            need_red = counts["Red"] <= counts[rival_col]
                    else:
                        need_red = False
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
                        tight_pace = frags_needed > max(1, turns_left)
                        best_is_double = bool((best_red.get("shard") or {}).get("double"))
                        picked_val = int(picked_row["total_stat"] + picked_row["sp"]) if picked_row else 0
                        red_val = int(best_red["total_stat"] + best_red["sp"])
                        val_gap = picked_val - red_val
                        # Keep trainings strong: only take a weak Red training (<22 total stat+SP) as a last resort
                        # (e.g. Slot 5 when Slot 1 isn't Red, or <=2 turns left), and never give up a big training (>22 gap; >15 in Finals)!
                        last_resort = (next_slot == 5 and slot1 != "Red") or turns_left <= 2
                        red_decent = (red_val >= 22) or best_is_double or last_resort
                        max_allowed_gap = 15 if anchor == 78 else (16 if tight_pace and not best_is_double else 22)
                        worth_override = red_decent and (val_gap <= max_allowed_gap)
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
        *,
        independent_pick: dict[str, Any] | None = None,
    ) -> Advice | None:
        anchor, _ = next_red_anchor(turn)
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        vital = int(chara.get("vital") or 50)
        facs = _extract_facility_table(state, pyramid.get("command_shards") or {})
        safe = [f for f in facs if f.get("enabled", True) and f["fail_pct"] <= 15]

        # If Blind AGY already selected a safe non-wisdom move (e.g. T77 Wit at 10% fail), honor it!
        ind_act = independent_pick.get("action") if isinstance(independent_pick, dict) else None
        if isinstance(ind_act, dict):
            ik = str(ind_act.get("kind") or "")
            if ik == "training":
                ifac = str(ind_act.get("facility") or "")
                row = next((f for f in safe if f["facility"] == ifac), None)
                if row is not None:
                    return _make_override_advice(
                        sweepy_advice,
                        action_type="training",
                        facility=ifac,
                        choice_slot=None,
                        reason=f"HOLD RED for T{anchor}! Follow AGY -> {ifac.title()} ({row['fail_pct']}% fail).",
                        state=state,
                        event_view=None,
                        source_tag="2nd Brain",
                    )
            elif ik in ("outing", "race") or (ik == "rest" and turn != 77):
                return _make_override_advice(
                    sweepy_advice,
                    action_type=ik,
                    facility=None,
                    choice_slot=None,
                    reason=f"HOLD RED for T{anchor}! Follow AGY -> {ik.title()}.",
                    state=state,
                    event_view=None,
                    source_tag="2nd Brain",
                )

        # On T77 (last training turn before T78 Final + Red +50 Energy), NEVER Rest if any safe training (e.g. Wit) exists!
        if (vital < 35 and turn != 77) or not safe:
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
        _anc_pos, passion_active = _detect_ancestors_state(state)
        ctx: dict[str, Any] = {
            "trainee": mdb.card_name(chara.get("card_id")),
            "scenario": "Grand Masters" if scen_id == 5 else "Grand Live",
            "calendar": turn_calendar_label(turn),
            "turn": turn,
            "next_red_anchor_turn": anchor,
            "turns_until_red_anchor": turns_to_anchor,
            "turns_until_summer": turns_until_summer(turn),
            "energy": f"{chara.get('vital', 0)}/{chara.get('max_vital', 100)}",
            "mood": int(chara.get("motivation") or 3),
            "sp": int(chara.get("skill_point") or 0),
            "fans": int(chara.get("fans") or 0),
            "ancestors_passion_active": passion_active,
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
            ms_target, lagging_cols = goddess_milestone_info(turn, pyramid["levels"])
            gm_pyr_ctx: dict[str, Any] = {
                "goddess_levels": pyramid["levels"],
                "milestone_target": ms_target,
                "lagging_colors": lagging_cols,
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
        anc_fac = next((f["facility"] for f in ctx["facilities"] if f.get("has_ancestors")), None)
        if anc_fac is not None:
            ctx["ancestors_facility"] = anc_fac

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

    def _build_independent_context(
        self,
        state: dict[str, Any],
        mdb: MasterDB,
        event_view: dict[str, Any] | None,
        turn: int,
        scen_id: int,
        pyramid: dict[str, Any],
    ) -> dict[str, Any]:
        """Build turn state for Stage 1 (completely blind — NO Sweepy pick included!)."""
        chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
        anchor, turns_to_anchor = next_red_anchor(turn)
        cmd_shards = pyramid.get("command_shards") or {} if pyramid else {}
        facs = _extract_facility_table(state, cmd_shards)
        _anc_pos, passion_active = _detect_ancestors_state(state)
        anc_fac = next((f["facility"] for f in facs if f.get("has_ancestors")), None)
        has_event = bool(event_view and event_view.get("choices"))
        any_fac_enabled = any(f.get("enabled", True) for f in facs) if facs else True
        mandatory_race_turn = (not has_event) and bool(facs) and (not any_fac_enabled)

        if has_event:
            screen = "event"
            available_actions = ["event"]
        elif mandatory_race_turn:
            screen = "mandatory_race"
            available_actions = ["race"]
            if pyramid and pyramid.get("ready_burst") == "Red" and not pyramid.get("active_goddess"):
                available_actions.append("wisdom")
        else:
            screen = "home"
            available_actions = ["training", "rest", "outing", "infirmary", "race"]
            if pyramid and pyramid.get("ready_burst") and not pyramid.get("active_goddess"):
                available_actions.append("wisdom")

        ctx: dict[str, Any] = {
            "screen": screen,
            "available_actions": available_actions,
            "mandatory_race_turn": mandatory_race_turn,
            "trainee": mdb.card_name(chara.get("card_id")),
            "scenario": "Grand Masters" if scen_id == 5 else "Grand Live",
            "calendar": turn_calendar_label(turn),
            "turn": turn,
            "next_red_anchor_turn": anchor,
            "turns_until_red_anchor": turns_to_anchor,
            "turns_until_summer": turns_until_summer(turn),
            "energy": f"{chara.get('vital', 0)}/{chara.get('max_vital', 100)}",
            "mood": int(chara.get("motivation") or 3),
            "sp": int(chara.get("skill_point") or 0),
            "fans": int(chara.get("fans") or 0),
            "ancestors_passion_active": passion_active,
            "ancestors_facility": anc_fac,
            "stats": {
                "spd": f"{chara.get('speed', 0)}/{chara.get('max_speed', 1500)}",
                "sta": f"{chara.get('stamina', 0)}/{chara.get('max_stamina', 1400)}",
                "pow": f"{chara.get('power', 0)}/{chara.get('max_power', 1500)}",
                "gut": f"{chara.get('guts', 0)}/{chara.get('max_guts', 1300)}",
                "wit": f"{chara.get('wiz', 0)}/{chara.get('max_wiz', 1300)}",
            },
        }
        if pyramid:
            other_shards = _extract_other_command_shards(cmd_shards)
            ms_target, lagging_cols = goddess_milestone_info(turn, pyramid["levels"])
            gm_pyr_ctx: dict[str, Any] = {
                "goddess_levels": pyramid["levels"],
                "milestone_target": ms_target,
                "lagging_colors": lagging_cols,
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

        if not has_event:
            ctx["facilities"] = facs
        else:
            ctx["active_event"] = event_view

        return ctx

    def _call_llm_json(
        self,
        mode: str,
        first_prompt: str,
        followup_prompt: str,
        *,
        gemini_prompt: str,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
        """Shared low-level JSON caller for both persistent `agy` and direct `gemini`."""
        if mode in ("agy", "agy_smart"):
            try:
                sess = self._get_agy_session()
                if sess is None:
                    return None, None, "agy CLI not found"
                res, err = sess.ask(first_prompt, followup_prompt, cancel_event=cancel_event)
                if err == "cancelled":
                    return None, None, "cancelled"
                if err or not isinstance(res, dict):
                    low = (err or "").lower()
                    if any(tok in low for tok in ("quota", "authentication required", "not authenticated", "login")):
                        with self._lock:
                            self._llm_exhausted = True
                    return None, None, err or "empty response"
                status = str(res.get("status") or "").upper()
                if status and status != "SUCCESS":
                    err_txt = str(res.get("error") or status)
                    low = err_txt.lower()
                    if any(tok in low for tok in ("quota", "limit", "auth", "exhausted", "credit")):
                        with self._lock:
                            self._llm_exhausted = True
                    return None, None, err_txt
                raw_text = str(res.get("response") or "").strip()
                parsed = _extract_json_object(raw_text)
                usage = res.get("usage") if isinstance(res.get("usage"), dict) else None
                if not isinstance(parsed, dict):
                    return None, usage, "non-JSON response"
                return parsed, usage, ""
            except Exception as exc:
                return None, None, f"{type(exc).__name__}: {str(exc)[:70]}"

        # Direct Gemini API
        try:
            client = self._get_client()
            if client is None:
                return None, None, "no Gemini API key"
            from google.genai import types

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
                contents=gemini_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            raw_text = str(getattr(resp, "text", "") or "").strip()
            parsed = _extract_json_object(raw_text)
            if not isinstance(parsed, dict):
                return None, None, "non-JSON response"
            return parsed, None, ""
        except Exception as exc:
            err_txt = str(exc)
            if "402" in err_txt or "RESOURCE_EXHAUSTED" in err_txt or "credits are depleted" in err_txt.lower():
                with self._lock:
                    self._llm_exhausted = True
                return None, None, "Gemini credits depleted (402)"
            return None, None, f"{type(exc).__name__}: {err_txt[:70]}"

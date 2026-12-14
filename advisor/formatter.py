from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from advisor.mdb import MasterDB
from advisor.skill_shop import terminal_skill_bundle

COMMAND_LABELS: dict[int, tuple[str, str, str | None]] = {
    # command_id -> (Headline, category, highlight_facility_key)
    101: ("TRAIN SPEED", "training", "speed"),
    105: ("TRAIN STAMINA", "training", "stamina"),
    102: ("TRAIN POWER", "training", "power"),
    103: ("TRAIN GUTS", "training", "guts"),
    106: ("TRAIN WIT", "training", "wiz"),
    601: ("SUMMER SPEED", "training", "speed"),
    602: ("SUMMER STAMINA", "training", "stamina"),
    603: ("SUMMER POWER", "training", "power"),
    604: ("SUMMER GUTS", "training", "guts"),
    605: ("SUMMER WIT", "training", "wiz"),
    701: ("REST", "rest", None),
    801: ("INFIRMARY", "infirmary", None),
    301: ("RECREATION / OUTING", "outing", None),
    302: ("RECREATION / OUTING", "outing", None),
    303: ("RECREATION / OUTING", "outing", None),
    304: ("SUMMER REST / OUTING", "outing", None),
    390: ("PAL / GROUP OUTING", "outing", None),
    401: ("RACE", "race", None),
}

RUNNING_STYLE_LABELS: dict[int, str] = {
    1: "Front Runner",
    2: "Pace Chaser",
    3: "Late Surger",
    4: "End Closer",
    5: "Runaway",
}

GODDESS_LABELS: dict[int, str] = {
    9040: "Darley Arabian (Red)",
    9041: "Godolphin Barb (Blue)",
    9042: "Byerley Turk (Yellow)",
}

CATEGORY_COLORS: dict[str, str] = {
    "training": "#2ecc71",
    "rest": "#3498db",
    "outing": "#f39c12",
    "infirmary": "#e74c3c",
    "race": "#ff6b6b",
    "event": "#9b59b6",
    "lesson": "#00cec9",
    "concert": "#fd79a8",
    "wisdom": "#f1c40f",
    "disagree": "#e056fd",
    "skills": "#74b9ff",
    "evolve": "#a29bfe",
    "minigame": "#e67e22",
    "finish": "#55efc4",
    "continue": "#7f8c8d",
    "searching": "#f39c12",
    "info": "#636e72",
    "error": "#d63031",
}


@dataclass
class Advice:
    category: str
    headline: str
    subline: str = ""
    extra_lines: list[str] = field(default_factory=list)
    highlight_facility: str | None = None
    highlight_choice_slot: int | None = None
    raw_op: str = ""
    action: dict[str, Any] = field(default_factory=dict)

    @property
    def color(self) -> str:
        return CATEGORY_COLORS.get(self.category, "#636e72")


def _find_command_info(state: dict[str, Any], cmd_id: int) -> dict[str, Any] | None:
    sources = [
        (state.get("home_info") or {}).get("command_info_array"),
        (state.get("live_data_set") or {}).get("command_info_array"),
        (state.get("venus_data_set") or {}).get("command_info_array"),
        state.get("command_info_array"),
    ]
    for arr in sources:
        if not isinstance(arr, list):
            continue
        for row in arr:
            if isinstance(row, dict) and int(row.get("command_id") or -1) == cmd_id:
                return row
    return None


def _summarize_training_row(row: dict[str, Any] | None) -> str:
    if not isinstance(row, dict):
        return ""
    stat_names = {1: "Spd", 2: "Sta", 3: "Pow", 4: "Gut", 5: "Wit"}
    parts: list[str] = []
    sp = 0
    energy = 0
    for item in row.get("params_inc_dec_info_array") or []:
        if not isinstance(item, dict):
            continue
        t = int(item.get("target_type") or 0)
        v = int(item.get("value") or 0)
        if v == 0:
            continue
        if t in stat_names:
            parts.append(f"{stat_names[t]} {'+' if v > 0 else ''}{v}")
        elif t == 30:
            sp += v
        elif t == 10:
            energy += v
    if sp:
        parts.append(f"SP {'+' if sp > 0 else ''}{sp}")
    if energy:
        parts.append(f"Energy {'+' if energy > 0 else ''}{energy}")
    fail_rate = row.get("failure_rate")
    if isinstance(fail_rate, int) and fail_rate > 0:
        parts.append(f"Fail {fail_rate}%")
    return " · ".join(parts)


def _active_or_ready_goddess(state: dict[str, Any]) -> str:
    venus = state.get("venus_data_set")
    if not isinstance(venus, dict):
        return "Goddess Wisdom"
    for eff in venus.get("venus_spirit_active_effect_info_array") or []:
        if isinstance(eff, dict):
            gid = int(eff.get("chara_id") or 0)
            if gid in GODDESS_LABELS:
                return GODDESS_LABELS[gid]
    # Check apex/top fragments in spirit_info_array if present
    spirits = venus.get("spirit_info_array") or []
    counts: dict[int, int] = {}
    for sp in spirits:
        if isinstance(sp, dict):
            snum = int(sp.get("spirit_num") or 0)
            sid = int(sp.get("spirit_id") or 0)
            if snum == 15 and sid > 0:
                pass
            if sid > 0:
                counts[sid] = counts.get(sid, 0) + 1
    return "Goddess Wisdom"


def format_decision(
    decision: dict[str, Any],
    state: dict[str, Any],
    mdb: MasterDB,
    *,
    burn_clocks: bool = False,
) -> Advice:
    op = str(decision.get("op") or "").strip()
    params = decision.get("params") if isinstance(decision.get("params"), dict) else {}

    if op == "rpc_step":
        return _format_rpc_step(params, state, mdb, burn_clocks=burn_clocks)

    if op in ("race_macro", "race_resume_macro"):
        return _format_race_macro(op, params, state, mdb, burn_clocks=burn_clocks)

    if op == "venus_race_macro":
        phase = str(params.get("phase") or "entry")
        clock_note = " · Use Clock if not 1st" if burn_clocks else ""
        if phase == "entry":
            headline = "ENTER GRAND MASTERS RACE"
            subline = f"Enter the Goddess Cup / Grand Masters race now{clock_note}"
        elif phase == "start":
            headline = "START GRAND MASTERS RACE"
            subline = f"Proceed to start the Grand Masters race{clock_note}"
        else:
            headline = f"FINISH GRAND MASTERS RACE ({phase})"
            subline = "Tap through the race result screen"
        return Advice(
            category="race",
            headline=headline,
            subline=subline,
            raw_op=op,
            action={"kind": "venus_race", "phase": phase, "burn_clocks": bool(burn_clocks)},
        )

    if op == "terminal_skills":
        raw_arr = (
            params.get("gain_skill_info_array")
            or params.get("skill_select_array")
            or params.get("skill_Select_array")
            or []
        )
        if not raw_arr:
            raw_arr = terminal_skill_bundle(state.get("chara_info"))
        return _format_skill_list(raw_arr, mdb, title_prefix="BUY FINAL SKILLS", raw_op=op)

    if op == "terminal_finish":
        return Advice(
            category="finish",
            headline="FINISH CAREER",
            subline="Complete the career on the final screen",
            raw_op=op,
        )

    return Advice(
        category="info",
        headline=f"ACTION: {op}",
        subline=str(params)[:160],
        raw_op=op,
    )


def _format_rpc_step(
    params: dict[str, Any],
    state: dict[str, Any],
    mdb: MasterDB,
    *,
    burn_clocks: bool = False,
) -> Advice:
    endpoint = str(params.get("endpoint") or "").strip()
    payload = params.get("payload") if isinstance(params.get("payload"), dict) else {}

    if endpoint.endswith("/exec_command"):
        raw_cmd_id = int(payload.get("command_id") or 0)
        cmd_group_id = int(payload.get("command_group_id") or 0)
        eff_cmd_id = raw_cmd_id if raw_cmd_id != 0 else cmd_group_id
        select_id = int(payload.get("select_id") or 0)
        cmd_type = int(payload.get("command_type") or 0)

        headline, category, fac_key = COMMAND_LABELS.get(
            eff_cmd_id,
            (f"COMMAND #{eff_cmd_id}", "info", None),
        )
        # Distinguish Pal / Group Outing vs Normal Recreation when command_type==3
        subline = ""
        if category == "training":
            row = _find_command_info(state, raw_cmd_id) or _find_command_info(state, eff_cmd_id)
            subline = _summarize_training_row(row)
        elif category == "outing" or cmd_type == 3:
            category = "outing"
            if eff_cmd_id == 390 or select_id > 0:
                headline = "PAL / GROUP OUTING"
                subline = f"Choose Recreation -> Pal / Date outing (slot {select_id})" if select_id > 0 else "Choose Recreation -> Pal / Group outing"
            elif eff_cmd_id == 304:
                headline = "SUMMER REST / OUTING"
                subline = "Take Rest / Recreation during Summer Camp"
            else:
                headline = "RECREATION (SOLO OUTING)"
                subline = "Choose regular Recreation (not Pal outing)"
        elif category == "rest":
            subline = "Recover energy on the home screen"
        elif category == "infirmary":
            subline = "Visit Infirmary to cure negative condition"

        return Advice(
            category=category,
            headline=headline,
            subline=subline,
            highlight_facility=fac_key,
            raw_op=f"rpc_step:{endpoint}",
            action={
                "kind": category,
                "command_id": eff_cmd_id,
                "command_type": cmd_type,
                "select_id": select_id,
                "facility": fac_key,
                "is_pal_outing": bool(eff_cmd_id == 390 or select_id > 0),
                "is_summer": bool(eff_cmd_id in (304, 601, 602, 603, 604, 605)),
            },
        )

    if endpoint.endswith("/check_event"):
        choice_num = int(payload.get("choice_number") or 0)
        events = state.get("unchecked_event_array") or []
        ev = events[0] if isinstance(events, list) and events and isinstance(events[0], dict) else {}
        story_id = ev.get("story_id")
        contents = ev.get("event_contents_info") if isinstance(ev.get("event_contents_info"), dict) else {}
        choices = contents.get("choice_array") or ev.get("choice_array") or []
        choice_count = len(choices) if isinstance(choices, list) else 0
        ev_name = mdb.story_name(story_id) if story_id else f"Event #{payload.get('event_id', '?')}"
        if choice_num <= 0:
            return Advice(
                category="continue",
                headline="CONTINUE EVENT",
                subline=ev_name,
                raw_op=f"rpc_step:{endpoint}",
                action={"kind": "continue"},
            )
        return Advice(
            category="event",
            headline=f"PICK CHOICE #{choice_num}",
            subline=f"Event: {ev_name} (Choice {choice_num} from top)",
            highlight_choice_slot=choice_num,
            raw_op=f"rpc_step:{endpoint}",
            action={"kind": "event", "choice_slot": choice_num, "choice_count": choice_count},
        )

    if endpoint.endswith("/master_square"):
        sq_id = int(payload.get("square_id") or 0)
        sq_meta = mdb.square_info(sq_id)
        lesson = params.get("lesson") if isinstance(params.get("lesson"), dict) else {}
        title = str(lesson.get("label") or "").strip() or sq_meta["title"]
        effect = str(lesson.get("detail") or "").strip() or sq_meta["effect"]
        kind = str(lesson.get("kind") or sq_meta["kind"]).strip().lower()

        slot_num: int | None = None
        board = (state.get("live_data_set") or {}).get("next_square_info_array")
        if isinstance(board, list):
            for idx, row in enumerate(board, 1):
                if isinstance(row, dict) and int(row.get("square_id") or 0) == sq_id:
                    slot_num = int(row.get("square_num") or idx)
                    break

        kind_word = "SONG" if kind == "song" else "LESSON"
        slot_txt = f" (Slot #{slot_num})" if slot_num is not None else ""
        headline = f"BUY {kind_word}: {title}{slot_txt}"
        subline = effect or f"Square ID {sq_id}"
        return Advice(
            category="lesson",
            headline=headline,
            subline=subline,
            raw_op=f"rpc_step:{endpoint}",
            action={"kind": "lesson", "square_id": sq_id, "slot": slot_num, "title": title},
        )

    if endpoint.endswith("/live_start"):
        return Advice(
            category="concert",
            headline="START GRAND LIVE CONCERT",
            subline="Tap the Concert button to perform now",
            raw_op=f"rpc_step:{endpoint}",
            action={"kind": "concert"},
        )

    if endpoint.endswith("/spirit_use"):
        goddess = _active_or_ready_goddess(state)
        return Advice(
            category="wisdom",
            headline=f"ACTIVATE {goddess.upper()}",
            subline="Use Goddess Wisdom on the home screen before training",
            raw_op=f"rpc_step:{endpoint}",
            action={"kind": "wisdom", "goddess": goddess},
        )

    if endpoint.endswith("/gain_skills"):
        raw_arr = (
            payload.get("gain_skill_info_array")
            or payload.get("skill_select_array")
            or payload.get("skill_Select_array")
            or []
        )
        return _format_skill_list(raw_arr, mdb, title_prefix="BUY SKILLS", raw_op=f"rpc_step:{endpoint}")

    if endpoint.endswith("/factor_select"):
        skill_ids = payload.get("skill_id_array")
        if isinstance(skill_ids, list) and skill_ids:
            names = [mdb.skill_name(sid) for sid in skill_ids]
            return Advice(
                category="evolve",
                headline=f"EVOLVE {len(names)} SKILL(S)",
                subline=", ".join(names),
                extra_lines=names,
                raw_op=f"rpc_step:{endpoint}",
            )
        return Advice(
            category="evolve",
            headline="CONFIRM SKILL EVOLUTION",
            subline="Confirm / skip evolution screen",
            raw_op=f"rpc_step:{endpoint}",
        )

    if endpoint.endswith("/minigame_end"):
        return Advice(
            category="minigame",
            headline="PLAY MINIGAME",
            subline="Complete the minigame (Claw Machine, etc.)",
            raw_op=f"rpc_step:{endpoint}",
        )

    if endpoint.endswith("/finish"):
        return Advice(
            category="finish",
            headline="FINISH CAREER",
            subline="Complete the career and roll sparks",
            raw_op=f"rpc_step:{endpoint}",
        )

    if endpoint.endswith("/race_entry"):
        return _format_race_macro(
            "race_macro",
            {
                "program_id": int(payload.get("program_id") or 0),
                "mandatory": bool(payload.get("mandatory", False)),
                "target_rank": int(payload.get("target_rank", 18) or 18),
            },
            state,
            mdb,
            burn_clocks=burn_clocks,
        )

    if endpoint.endswith("/change_running_style"):
        style_id = int(payload.get("running_style") or 0)
        style_str = RUNNING_STYLE_LABELS.get(style_id, f"Style #{style_id}")
        return Advice(
            category="race",
            headline=f"SET RUNNING STYLE: {style_str.upper()}",
            subline="Change running strategy before starting the race",
            raw_op=f"rpc_step:{endpoint}",
        )

    if endpoint.endswith("/load"):
        return Advice(
            category="info",
            headline="SYNCING STATE...",
            subline="Perform any screen refresh or wait for next response",
            raw_op=f"rpc_step:{endpoint}",
        )

    return Advice(
        category="info",
        headline=f"STEP: {endpoint}",
        subline=str(payload)[:160],
        raw_op=f"rpc_step:{endpoint}",
    )


def _format_race_macro(
    op: str,
    params: dict[str, Any],
    state: dict[str, Any],
    mdb: MasterDB,
    *,
    burn_clocks: bool = False,
) -> Advice:
    chara = state.get("chara_info") if isinstance(state.get("chara_info"), dict) else {}
    rsi = state.get("race_start_info") if isinstance(state.get("race_start_info"), dict) else {}
    pid = int(params.get("program_id") or rsi.get("program_id") or chara.get("race_program_id") or 0)
    info = mdb.race_info(pid) if pid > 0 else {"name": "Scheduled Race", "grade": "", "track": "", "distance": 0, "ground": ""}
    phase = str(params.get("phase") or ("start" if op == "race_resume_macro" else "entry"))
    style_id = params.get("running_style")
    style_str = RUNNING_STYLE_LABELS.get(int(style_id), "") if isinstance(style_id, int) else ""
    mandatory = bool(params.get("mandatory", False))
    target_rank = int(params.get("target_rank") or 18)
    clock_limit = 1 if burn_clocks else target_rank

    meta_bits = [b for b in (info.get("grade"), info.get("track"), f"{info['distance']}m" if info.get("distance") else "", info.get("ground")) if b]
    meta_str = " · ".join(meta_bits)

    if op == "race_resume_macro" and phase in ("end", "out"):
        headline = f"FINISH RACE: {info['name']}"
        subline = "Tap through the race results screen"
    elif op == "race_resume_macro":
        headline = f"START RACE: {info['name']}"
        parts = []
        if style_str:
            parts.append(f"Style: {style_str}")
        if meta_str:
            parts.append(meta_str)
        if mandatory and clock_limit < 18:
            parts.append(f"Clock if worse than P{clock_limit}")
        subline = "  |  ".join(parts) or "Start the race"
    else:
        headline = f"ENTER RACE: {info['name']}"
        parts = []
        if meta_str:
            parts.append(meta_str)
        if style_str:
            parts.append(f"Style: {style_str}")
        if mandatory and clock_limit < 18:
            parts.append(f"Clock if > P{clock_limit}")
        subline = "  |  ".join(parts)

    return Advice(
        category="race",
        headline=headline,
        subline=subline,
        raw_op=op,
        action={
            "kind": "race",
            "phase": phase,
            "program_id": pid,
            "race_name": str(info.get("name") or ""),
            "running_style": int(style_id) if isinstance(style_id, int) else 0,
            "mandatory": mandatory,
            "target_rank": target_rank,
            "clock_limit": clock_limit,
        },
    )


def _format_skill_list(
    raw_arr: Any,
    mdb: MasterDB,
    *,
    title_prefix: str,
    raw_op: str,
) -> Advice:
    names: list[str] = []
    if isinstance(raw_arr, list):
        for item in raw_arr:
            if isinstance(item, dict) and item.get("skill_id"):
                names.append(mdb.skill_name(item["skill_id"]))
            elif isinstance(item, int):
                names.append(mdb.skill_name(item))
    if not names:
        return Advice(
            category="skills",
            headline="NO SKILLS TO BUY",
            subline="Proceed without buying skills",
            raw_op=raw_op,
        )
    if len(names) == 1:
        headline = f"BUY SKILL: {names[0]}"
        subline = "Open Skills menu and purchase this skill"
    else:
        headline = f"{title_prefix} ({len(names)})"
        subline = ", ".join(names[:6]) + (f" (+{len(names) - 6} more)" if len(names) > 6 else "")
    return Advice(
        category="skills",
        headline=headline,
        subline=subline,
        extra_lines=names,
        raw_op=raw_op,
    )

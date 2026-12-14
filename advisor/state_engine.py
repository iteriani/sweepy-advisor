from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Callable

from advisor.brain_client import BrainAPIError, BrainCancelledError, BrainClient
from advisor.config import (
    AdvisorConfig,
    DEFAULT_MODEL_MODE,
    build_parent_brain_options,
    normalize_model_mode,
)
from advisor.formatter import Advice, GODDESS_LABELS, format_decision
from advisor.mdb import MasterDB
from advisor.outcomes import OutcomeTracker
from advisor.parent_catalog import ParentCatalog
from advisor.race_binary import decode_player_rank
from advisor.second_brain import SecondBrain, classify_command_action, parse_gm_pyramid
from advisor.skill_shop import terminal_skill_bundle
from advisor.stripper import strip_career_state

LEGACY_EVENT_ID = 205023
LEGACY_STORY_ID = 400005105
SUPPORTED_SCENARIOS = frozenset({3, 5})
SCENARIO_LABELS = {
    1: "URA Finale",
    2: "Unity Cup",
    3: "Grand Live",
    4: "Trackblazer",
    5: "Grand Masters",
}

CMD_FACILITY_MAP: dict[int, str] = {
    101: "speed",
    601: "speed",
    105: "stamina",
    602: "stamina",
    102: "power",
    603: "power",
    103: "guts",
    604: "guts",
    106: "wiz",
    605: "wiz",
}

_COMMON_WRAPPERS = ("single_mode_start_common", "single_mode_load_common")
_LIFT_KEYS = (
    "chara_info",
    "home_info",
    "unchecked_event_array",
    "race_condition_array",
    "race_random_program_array",
    "race_start_info",
    "race_history",
    "single_mode_finish_common",
    "venus_data_set",
    "succession_trained_chara_data",
    "single_mode_factor_select_common",
)
_CAREER_SIGNAL_KEYS = frozenset({
    "chara_info",
    "home_info",
    "single_mode_start_common",
    "single_mode_load_common",
    "live_data_set",
    "venus_data_set",
    "unchecked_event_array",
    "race_start_info",
    "race_reward_info",
    "race_scenario",
    "command_result",
    "single_mode_finish_common",
    "single_mode_factor_select_common",
})


def _event_choices(event: dict[str, Any]) -> list[Any]:
    contents = event.get("event_contents_info")
    if isinstance(contents, dict):
        choices = contents.get("choice_array")
        if isinstance(choices, list) and choices:
            return choices
    direct = event.get("choice_array")
    if isinstance(direct, list):
        return direct
    return []


def _is_multi_choice_event(event: dict[str, Any]) -> bool:
    raw_eid = event.get("event_id")
    eid = int(raw_eid) if isinstance(raw_eid, int) and not isinstance(raw_eid, bool) else 0
    raw_sid = event.get("story_id")
    sid = 0
    if isinstance(raw_sid, int) and not isinstance(raw_sid, bool):
        sid = raw_sid
    elif isinstance(raw_sid, str) and raw_sid.strip().isdigit():
        sid = int(raw_sid.strip())
    choices = _event_choices(event)
    return len(choices) > 1 or eid == LEGACY_EVENT_ID or sid == LEGACY_STORY_ID


def _normalize_update(raw: dict[str, Any]) -> dict[str, Any]:
    state = dict(raw)
    for wrapper_key in _COMMON_WRAPPERS:
        common = state.get(wrapper_key)
        if isinstance(common, dict):
            for lift_key in _LIFT_KEYS:
                if state.get(lift_key) is None and lift_key in common:
                    state[lift_key] = common[lift_key]
    return state


def _extract_facilities(state: dict[str, Any]) -> dict[str, dict[str, int]]:
    out = {
        "speed": {"stat": 0, "sp": 0, "energy": 0, "fail": 0},
        "stamina": {"stat": 0, "sp": 0, "energy": 0, "fail": 0},
        "power": {"stat": 0, "sp": 0, "energy": 0, "fail": 0},
        "guts": {"stat": 0, "sp": 0, "energy": 0, "fail": 0},
        "wiz": {"stat": 0, "sp": 0, "energy": 0, "fail": 0},
    }
    cmd_arr: list[Any] = []
    for container_key in ("home_info", "live_data_set", "venus_data_set", "free_data_set"):
        box = state.get(container_key)
        if isinstance(box, dict) and isinstance(box.get("command_info_array"), list):
            cmd_arr.extend(box["command_info_array"])
    if isinstance(state.get("command_info_array"), list):
        cmd_arr.extend(state["command_info_array"])

    for cmd in cmd_arr:
        if not isinstance(cmd, dict):
            continue
        cmd_id = cmd.get("command_id")
        if cmd_id not in CMD_FACILITY_MAP:
            continue
        inc_dec = cmd.get("params_inc_dec_info_array")
        if not isinstance(inc_dec, list):
            continue
        fac_key = CMD_FACILITY_MAP[cmd_id]
        stat_val = 0
        sp_val = 0
        energy_val = 0
        for item in inc_dec:
            if not isinstance(item, dict):
                continue
            t_type = item.get("target_type")
            val = int(item.get("value") or 0)
            if t_type in (1, 2, 3, 4, 5):
                stat_val += val
            elif t_type == 30:
                sp_val += val
            elif t_type == 10:
                energy_val += val
        out[fac_key] = {
            "stat": stat_val,
            "sp": sp_val,
            "energy": energy_val,
            "fail": int(cmd.get("failure_rate") or 0),
        }
    return out


class AdvisorEngine:
    """
    Bridges live Frida traffic (requests + responses) -> merged career state + delta ->
    Sweepy Brain Server -> human-readable Advice events for the overlay or CLI.
    """

    def __init__(
        self,
        config: AdvisorConfig,
        mdb: MasterDB,
        on_event: Callable[[dict[str, Any]], None],
        *,
        brain_factory: Callable[..., BrainClient] = BrainClient,
        outcomes_path: str | None = None,
    ) -> None:
        self.config = config
        self.mdb = mdb
        self.on_event = on_event
        self._brain_factory = brain_factory
        self.outcomes = OutcomeTracker(mdb, path=outcomes_path)
        self.parent_catalog = ParentCatalog()
        self.second_brain = SecondBrain(
            mode=str(config.data.get("second_brain_mode") or "agy"),
            api_key=str(config.data.get("gemini_api_key") or ""),
            model=str(config.data.get("second_brain_model") or "gemini-4-hydrogen-low"),
        )

        self._lock = threading.RLock()
        self._brain: BrainClient | None = None

        # Career state & session tracking
        self._viewer_id: str = ""
        self._viewer_id_hash: str = ""
        self._active_sm_cid: int = 0
        self._scenario_id: int = 0
        self._state: dict[str, Any] = {}
        self._resume_pending: bool = True

        # Delta tracking for Sweepy server
        self._pending_drained_stories: list[int] = []
        self._pending_settled_races: list[dict[str, int]] = []
        self._last_command: dict[str, Any] | None = None
        self._last_req_command_id: int = 0
        self._pending_choice_slot: int | None = None
        self._pending_skill_buy_req: bool = False
        self._active_single_choice: tuple[int, int] | None = None  # (event_id, story_id)
        self._rejected_skills: list[int] = []
        self._rejected_turn: int = 0

        # Race tracking
        self._in_race_pid: int = 0
        self._in_race_turn: int = 0
        self._in_race_rank: int = 1
        self._last_advised_race: dict[str, Any] | None = None

        # Async decision coordination
        self._last_fingerprint: str | None = None
        self._req_gen: int = 0
        self._active_cancel: threading.Event | None = None
        self._last_advice: Advice | None = None
        self._last_event_view: dict[str, Any] | None = None

        self._rebuild_brain()

    def _emit(self, event_type: str, **payload: Any) -> None:
        try:
            self.on_event({"type": event_type, **payload})
        except Exception:
            pass

    def _rebuild_brain(self) -> None:
        with self._lock:
            old = self._brain
            self._brain = None
            if old is not None:
                old.close()
            api_url = self.config.data["api_url"]
            api_key = self.config.data["api_key"]
            try:
                self._brain = self._brain_factory(
                    api_url,
                    api_key,
                    on_key_refresh=self._on_key_refreshed,
                )
            except Exception as exc:
                self._emit("brain_status", status="error", detail=str(exc))

    def _on_key_refreshed(self, new_key: str) -> None:
        self.config.update(api_key=new_key)
        self._emit("key_updated", has_key=bool(new_key))

    def update_config(self, **patch: Any) -> None:
        needs_brain = any(k in patch for k in ("api_url", "api_key"))
        needs_session_reset = any(k in patch for k in ("mode", "parent_config"))
        if "advise_skills" in patch:
            with self._lock:
                self._rejected_skills.clear()
        self.config.update(**patch)
        if any(k in patch for k in ("second_brain_mode", "gemini_api_key", "second_brain_model")):
            self.second_brain.configure(
                mode=self.config.data.get("second_brain_mode"),
                api_key=self.config.data.get("gemini_api_key"),
                model=self.config.data.get("second_brain_model"),
            )
        if needs_brain:
            self._rebuild_brain()
            self.check_brain_async()
        elif needs_session_reset:
            self.reset_session_async()

    def request_free_key_async(self) -> None:
        def _worker() -> None:
            self._emit("brain_status", status="working", detail="Requesting free key...")
            try:
                with self._lock:
                    brain = self._brain
                if brain is None:
                    self._rebuild_brain()
                    brain = self._brain
                assert brain is not None
                key = brain.request_new_key()
                self.config.update(api_key=key)
                self._emit("key_updated", has_key=True, key_preview=f"{key[:6]}...{key[-4:]}")
                self._emit("brain_status", status="ready", detail="Key acquired & ready")
                self.reask_now()
            except Exception as exc:
                self._emit("brain_status", status="error", detail=f"Key error: {exc}")

        threading.Thread(target=_worker, name="sweepy-key", daemon=True).start()

    def check_brain_async(self) -> None:
        def _worker() -> None:
            with self._lock:
                brain = self._brain
            if brain is None or not brain.api_key:
                self._emit("brain_status", status="no_key", detail="No API key (paste key or click Get Key)")
                return
            try:
                meta = brain.meta()
                scenarios = ", ".join(str(s).upper() for s in (meta.get("scenarios") or []))
                gm_meta = meta.get("gm_model") if isinstance(meta.get("gm_model"), dict) else {}
                parent_tag = "+Parent" if gm_meta.get("parent_ready") else ""
                self._emit("brain_status", status="ready", detail=f"Connected ({scenarios or 'OK'}{parent_tag})")
            except Exception as exc:
                self._emit("brain_status", status="error", detail=str(exc)[:100])

        threading.Thread(target=_worker, name="sweepy-meta", daemon=True).start()

    def _ensure_viewer_hash(self, raw_vid: Any = None) -> str:
        if raw_vid is not None and str(raw_vid).strip() not in ("", "0"):
            self._viewer_id = str(raw_vid).strip()
        salt = self.config.data["account_salt"]
        material = f"{salt}:{self._viewer_id}" if self._viewer_id else f"{salt}:local-advisor"
        self._viewer_id_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
        return self._viewer_id_hash

    def reset_session_async(self) -> None:
        """Close the current career session on Sweepy server and force a fresh resume query."""
        with self._lock:
            brain = self._brain
            vid_hash = self._viewer_id_hash
            scen = self._scenario_id
            self._resume_pending = True
            self._last_fingerprint = None
            self._pending_drained_stories.clear()
            self._pending_settled_races.clear()
            self._last_command = None
            self._rejected_skills.clear()
            self._rejected_turn = 0
            state_snap = dict(self._state)
            if self._active_cancel is not None:
                self._active_cancel.set()

        def _worker() -> None:
            self.second_brain.reset_session(final_state=state_snap, mdb=self.mdb)
            if brain is not None and vid_hash and scen in SUPPORTED_SCENARIOS:
                try:
                    brain.close_career(vid_hash, scenario_id=scen)
                except Exception:
                    pass
            self._emit("log", message="Brain session reset — requesting fresh advice")
            self.reask_now()

        threading.Thread(target=_worker, name="sweepy-reset", daemon=True).start()

    def reask_now(self) -> None:
        """Force re-querying the brain for the current state even if fingerprint matches."""
        with self._lock:
            if not self._state or not isinstance(self._state.get("chara_info"), dict):
                return
            self._last_fingerprint = None
            self._schedule_decision_locked(force=True)

    def dump_current_state(self) -> dict[str, Any]:
        with self._lock:
            if not self._state:
                return {}
            scen = self._scenario_id or 5
            return {
                "scenario_id": scen,
                "viewer_id_hash": self._viewer_id_hash,
                "state": strip_career_state(self._state, scenario_id=scen),
            }

    def close(self) -> None:
        with self._lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            brain = self._brain
            self._brain = None
            state_snap = dict(self._state)
        if brain is not None:
            brain.close()
        self.second_brain.close(final_state=state_snap, mdb=self.mdb)

    # ------------------------------------------------------------------
    # Live packet ingestion (called from Frida thread)
    # ------------------------------------------------------------------
    def on_packet(self, decoded: Any, is_request: bool) -> None:
        if not isinstance(decoded, dict):
            return
        with self._lock:
            if is_request:
                self._handle_request_locked(decoded)
            else:
                self._handle_response_locked(decoded)

    def _handle_request_locked(self, decoded: dict[str, Any]) -> None:
        payload = decoded.get("payload") if isinstance(decoded.get("payload"), dict) else decoded
        if not isinstance(payload, dict):
            return

        if payload.get("viewer_id"):
            self._ensure_viewer_hash(payload.get("viewer_id"))

        if "choice_number" in payload:
            try:
                cnum = int(payload["choice_number"])
                self.outcomes.on_choice_request(cnum)
                if cnum > 0:
                    self._pending_choice_slot = cnum
            except (TypeError, ValueError):
                pass

        if "command_id" in payload or "command_group_id" in payload:
            raw_cid = int(payload.get("command_id") or 0)
            self._last_req_command_id = raw_cid if raw_cid != 0 else int(payload.get("command_group_id") or 0)

        if any(k in payload for k in ("gain_skill_info_array", "skill_select_array", "skill_Select_array")):
            self._pending_skill_buy_req = True

    def _handle_response_locked(self, decoded: dict[str, Any]) -> None:
        headers = decoded.get("data_headers")
        if isinstance(headers, dict):
            if headers.get("viewer_id"):
                self._ensure_viewer_hash(headers.get("viewer_id"))
            rc = headers.get("result_code")
            if rc is not None and int(rc) != 1:
                return

        data_block = decoded.get("data")
        if not isinstance(data_block, dict):
            return

        if not any(k in data_block for k in _CAREER_SIGNAL_KEYS):
            if not self._state:
                keys_preview = ", ".join(sorted(str(k) for k in data_block.keys())[:6])
                self._emit("log", message=f"[Frida] Saw non-career response ({keys_preview})")
            return

        update = _normalize_update(data_block)
        has_wrapper = any(isinstance(data_block.get(k), dict) for k in _COMMON_WRAPPERS)

        # Detect manual skill purchase (request flag or skill-only chara_info response)
        prev_chara = self._state.get("chara_info") if isinstance(self._state.get("chara_info"), dict) else {}
        inc_chara_pre = update.get("chara_info") if isinstance(update.get("chara_info"), dict) else None
        is_skill_buy_resp = False
        if self._pending_skill_buy_req:
            self._pending_skill_buy_req = False
            if inc_chara_pre is not None and not has_wrapper:
                is_skill_buy_resp = True
        elif (
            not has_wrapper
            and inc_chara_pre is not None
            and prev_chara
            and (set(data_block.keys()) & _CAREER_SIGNAL_KEYS) == {"chara_info"}
            and int(inc_chara_pre.get("turn") or 0) == int(prev_chara.get("turn") or 0)
            and int(inc_chara_pre.get("playing_state") or 0) == int(prev_chara.get("playing_state") or 0)
            and (
                inc_chara_pre.get("skill_array") != prev_chara.get("skill_array")
                or int(inc_chara_pre.get("skill_point") or 0) < int(prev_chara.get("skill_point") or 0)
            )
        ):
            is_skill_buy_resp = True

        # Detect career switch
        inc_chara = update.get("chara_info")
        if isinstance(inc_chara, dict):
            new_sm_cid = int(inc_chara.get("single_mode_chara_id") or 0)
            if new_sm_cid > 0 and self._active_sm_cid > 0 and new_sm_cid != self._active_sm_cid:
                old_brain = self._brain
                old_hash = self._viewer_id_hash
                old_scen = self._scenario_id
                if old_brain is not None and old_hash and old_scen in SUPPORTED_SCENARIOS:
                    threading.Thread(
                        target=lambda: self._safe_close_old(old_brain, old_hash, old_scen),
                        daemon=True,
                    ).start()
                self._reset_career_locked()
            if new_sm_cid > 0:
                self._active_sm_cid = new_sm_cid

        # Snapshot pre-merge metrics & active goddess for execution delta logging
        prev_state_snap = {"chara_info": dict(prev_chara)} if prev_chara else {}
        prev_active_goddess = (
            parse_gm_pyramid(self._state).get("active_goddess")
            if isinstance(self._state.get("venus_data_set"), dict)
            else None
        )

        # Track last_command BEFORE overwriting home_info
        cmd_res = update.get("command_result")
        exec_cmd_id = 0
        exec_cmd_result_state: int | None = None
        if isinstance(cmd_res, dict) and isinstance(self._state.get("chara_info"), dict):
            pre_turn = int(self._state["chara_info"].get("turn") or 1)
            eff_cmd_id = int(cmd_res.get("command_id") or self._last_req_command_id or 0)
            exec_cmd_id = eff_cmd_id
            exec_cmd_result_state = int(cmd_res.get("result_state") or 0)
            partners: list[int] = []
            cmd_array = (
                (self._state.get("home_info") or {}).get("command_info_array")
                or (self._state.get("live_data_set") or {}).get("command_info_array")
                or []
            )
            if isinstance(cmd_array, list):
                for row in cmd_array:
                    if isinstance(row, dict) and int(row.get("command_id") or -1) == eff_cmd_id:
                        partners = [int(p) for p in (row.get("training_partner_array") or [])]
                        break
            if eff_cmd_id > 0:
                self._last_command = {
                    "turn": pre_turn,
                    "command_id": eff_cmd_id,
                    "result_state": exec_cmd_result_state,
                    "partners": partners,
                }
            self._last_req_command_id = 0

        # Detect race exit (race_out / venus_race_out) before merge
        state_vds = self._state.get("venus_data_set") if isinstance(self._state.get("venus_data_set"), dict) else {}
        was_in_race = bool(
            self._in_race_pid > 0
            or self._state.get("race_start_info")
            or self._state.get("race_reward_info")
            or state_vds.get("race_start_info")
            or state_vds.get("race_reward_info")
        )
        inc_vds = update.get("venus_data_set") if isinstance(update.get("venus_data_set"), dict) else {}
        inc_rsi = update.get("race_start_info") or inc_vds.get("race_start_info")
        inc_scen = update.get("race_scenario") or inc_vds.get("race_scenario")
        inc_reward = update.get("race_reward_info") or inc_vds.get("race_reward_info")
        inc_playing_state = int(inc_chara.get("playing_state") or 0) if isinstance(inc_chara, dict) else 0
        prev_turn = int((self._state.get("chara_info") or {}).get("turn") or 0)
        inc_turn = int(inc_chara.get("turn") or 0) if isinstance(inc_chara, dict) else prev_turn

        clear_race = False
        if was_in_race and not inc_rsi and not inc_scen and not inc_reward:
            if (
                isinstance(update.get("home_info"), dict)
                or inc_playing_state in (1, 5, 10)
                or (inc_turn > prev_turn and prev_turn > 0)
                or "race_history" in data_block
            ):
                clear_race = True
                if self._in_race_pid > 0:
                    self._pending_settled_races.append({
                        "turn": self._in_race_turn or prev_turn or 1,
                        "program_id": self._in_race_pid,
                        "result_rank": self._in_race_rank,
                    })
                self._in_race_pid = 0
                self._in_race_turn = 0
                self._in_race_rank = 1
                self._last_advised_race = None

        # Merge career state identically to MacroCareerRunner._merge_career_state
        if has_wrapper:
            self._state.clear()
            self._state["unchecked_event_array"] = []
            self._state["race_condition_array"] = []

        for key in (
            "chara_info",
            "home_info",
            "live_data_set",
            "venus_data_set",
            "race_reward_info",
            "command_result",
            "single_mode_finish_common",
            "succession_trained_chara_data",
            "single_mode_factor_select_common",
        ):
            val = update.get(key)
            if isinstance(val, dict):
                if key in ("live_data_set", "venus_data_set") and isinstance(self._state.get(key), dict):
                    merged = dict(self._state[key])
                    merged.update(val)
                    self._state[key] = merged
                else:
                    self._state[key] = val

        if "unchecked_event_array" in data_block or has_wrapper:
            evs = update.get("unchecked_event_array")
            if isinstance(evs, list):
                self._state["unchecked_event_array"] = evs
        if "race_condition_array" in data_block or has_wrapper:
            rca = update.get("race_condition_array")
            if isinstance(rca, list):
                self._state["race_condition_array"] = rca
        if "race_history" in data_block or has_wrapper:
            rh = update.get("race_history")
            if isinstance(rh, list):
                self._state["race_history"] = rh

        if clear_race:
            self._state["race_start_info"] = None
            self._state["race_scenario"] = None
            self._state.pop("race_reward_info", None)
            if isinstance(self._state.get("venus_data_set"), dict):
                vds_clean = dict(self._state["venus_data_set"])
                vds_clean.pop("race_start_info", None)
                vds_clean.pop("race_scenario", None)
                vds_clean.pop("race_reward_info", None)
                self._state["venus_data_set"] = vds_clean
        else:
            if ("race_start_info" in data_block or has_wrapper) and update.get("race_start_info") is not None:
                self._state["race_start_info"] = update["race_start_info"]
            elif isinstance(inc_rsi, dict):
                self._state["race_start_info"] = inc_rsi
            if inc_scen is not None:
                self._state["race_scenario"] = inc_scen

        # Track scenario_id
        chara = self._state.get("chara_info") if isinstance(self._state.get("chara_info"), dict) else {}
        detected_scen = int(chara.get("scenario_id") or 0)
        if detected_scen > 0:
            self._scenario_id = detected_scen
        elif isinstance(self._state.get("venus_data_set"), dict):
            self._scenario_id = 5
        elif isinstance(self._state.get("live_data_set"), dict):
            self._scenario_id = 3

        # Track drained single-choice events
        current_events = self._state.get("unchecked_event_array") or []
        if self._active_single_choice is not None:
            prev_eid, prev_sid = self._active_single_choice
            still_same = (
                bool(current_events)
                and isinstance(current_events[0], dict)
                and int(current_events[0].get("event_id") or 0) == prev_eid
            )
            if not still_same:
                if prev_sid > 0:
                    self._pending_drained_stories.append(prev_sid)
                self._active_single_choice = None

        # Update dumper's outcome tracker & event cards
        event_view = None
        if "unchecked_event_array" in data_block or has_wrapper:
            event_view = self.outcomes.on_response_events(chara if chara else None, current_events)
            self._last_event_view = event_view
            self._emit("event_view", event=event_view)

        # Emit telemetry update for UI
        self._emit_telemetry_locked()

        # Log actual player executions & deltas for post-run Sweepy vs 2nd Brain analysis
        new_active_goddess = (
            parse_gm_pyramid(self._state).get("active_goddess")
            if isinstance(self._state.get("venus_data_set"), dict)
            else None
        )
        if exec_cmd_id > 0:
            self._pending_choice_slot = None
            self.second_brain.record_execution(
                classify_command_action(exec_cmd_id),
                self._state,
                result_state=exec_cmd_result_state,
                before_state=prev_state_snap,
            )
        elif self._pending_choice_slot is not None and not is_skill_buy_resp and not has_wrapper:
            chosen = self._pending_choice_slot
            self._pending_choice_slot = None
            self.second_brain.record_execution(
                {"kind": "event", "choice_slot": chosen},
                self._state,
                before_state=prev_state_snap,
            )
        elif not has_wrapper and prev_active_goddess is None and new_active_goddess is not None:
            self.second_brain.record_execution(
                {"kind": "wisdom", "goddess": new_active_goddess},
                self._state,
                before_state=prev_state_snap,
            )

        # Mid-race rank prediction / race end handling
        cur_turn = int(chara.get("turn") or 0)
        sm_cid = int(chara.get("single_mode_chara_id") or 0)

        if isinstance(inc_rsi, dict) and inc_rsi.get("program_id"):
            new_pid = int(inc_rsi["program_id"])
            if not was_in_race and new_pid > 0:
                self.second_brain.record_execution(
                    {"kind": "race", "program_id": new_pid},
                    self._state,
                    before_state=prev_state_snap,
                )
            self._in_race_pid = new_pid
            self._in_race_turn = cur_turn or self._in_race_turn

        if isinstance(inc_scen, str) and inc_scen.strip():
            cur_vds = self._state.get("venus_data_set") if isinstance(self._state.get("venus_data_set"), dict) else {}
            rsi_full = (
                inc_rsi
                if isinstance(inc_rsi, dict)
                else (self._state.get("race_start_info") or cur_vds.get("race_start_info") or {})
            )
            horses = rsi_full.get("race_horse_data") if isinstance(rsi_full, dict) else None
            if isinstance(horses, list) and sm_cid > 0:
                try:
                    rank = decode_player_rank(inc_scen, horses, sm_cid)
                    self._in_race_rank = rank
                    adv_race = self._last_advised_race or {}
                    mandatory = bool(adv_race.get("mandatory", False))
                    target_rank = int(adv_race.get("target_rank") or 18)
                    clock_limit = 1 if self.config.data["burn_clocks"] else target_rank
                    if mandatory and rank > clock_limit:
                        adv = Advice(
                            category="infirmary",
                            headline=f"PREDICTED FINISH: P{rank} — USE ALARM CLOCK!",
                            subline=f"Goal requires P{clock_limit} or better",
                            raw_op="race_prediction",
                        )
                    else:
                        adv = Advice(
                            category="race",
                            headline=f"RACE RUNNING · PREDICTED FINISH: P{rank}",
                            subline="Wait for race to finish and tap through results",
                            raw_op="race_prediction",
                        )
                    self._set_advice_locked(adv)
                    return
                except Exception:
                    pass

        if isinstance(inc_reward, dict) and inc_reward.get("result_rank") is not None:
            self._in_race_rank = int(inc_reward["result_rank"])
            adv_race = self._last_advised_race or {}
            race_info = self.mdb.race_info(self._in_race_pid) if self._in_race_pid > 0 else {}
            race_name = str((race_info or {}).get("name") or (f"Program {self._in_race_pid}" if self._in_race_pid > 0 else "GM Race"))
            self.second_brain.record_race_result(
                turn=self._in_race_turn or cur_turn,
                program_id=self._in_race_pid,
                race_name=race_name,
                result_rank=self._in_race_rank,
                state=self._state,
                target_rank=adv_race.get("target_rank"),
                mandatory=bool(adv_race.get("mandatory", False)),
            )
            self._set_advice_locked(
                Advice(
                    category="race",
                    headline=f"RACE FINISHED: P{self._in_race_rank}",
                    subline="Tap Next to return to career screen",
                    raw_op="race_end",
                )
            )
            return

        if isinstance(data_block.get("single_mode_finish_common"), dict):
            self.second_brain.record_run_summary(self._state, self.mdb, completed=True)

        # Ignore manual skill purchases (still merged above so SP telemetry updates)
        if is_skill_buy_resp:
            advise_skills = bool(self.config.data.get("advise_skills", False))
            last_was_skill_advice = bool(
                self._last_advice is not None and self._last_advice.category == "skills"
            )
            if not advise_skills or not last_was_skill_advice:
                return

        # Decide whether to consult Sweepy brain
        if self.config.data.get("auto_ask", True):
            self._schedule_decision_locked(force=False)

    def _safe_close_old(self, brain: BrainClient, vid_hash: str, scen: int) -> None:
        try:
            brain.close_career(vid_hash, scenario_id=scen)
        except Exception:
            pass

    def _reset_career_locked(self) -> None:
        self.second_brain.reset_session(final_state=dict(self._state), mdb=self.mdb)
        self._state.clear()
        self._pending_choice_slot = None
        self._pending_drained_stories.clear()
        self._pending_settled_races.clear()
        self._last_command = None
        self._pending_skill_buy_req = False
        self._active_single_choice = None
        self._rejected_skills.clear()
        self._rejected_turn = 0
        self._in_race_pid = 0
        self._in_race_turn = 0
        self._in_race_rank = 1
        self._last_advised_race = None
        self._last_fingerprint = None
        self._resume_pending = True
        self.outcomes.reset_pending()

    def _emit_telemetry_locked(self) -> None:
        chara = self._state.get("chara_info") if isinstance(self._state.get("chara_info"), dict) else {}
        if not chara:
            return
        card_id = chara.get("card_id")
        turn = int(chara.get("turn") or 0)
        support_ids = {
            int(c.get("support_card_id") or 0)
            for c in (chara.get("support_card_array") or [])
            if isinstance(c, dict)
        }
        telemetry: dict[str, Any] = {
            "card_id": card_id,
            "single_mode_chara_id": int(chara.get("single_mode_chara_id") or 0),
            "chara_name": self.mdb.card_name(card_id),
            "scenario_id": self._scenario_id,
            "scenario_label": SCENARIO_LABELS.get(self._scenario_id, f"Scenario {self._scenario_id}"),
            "turn": turn,
            "playing_state": int(chara.get("playing_state") or 0),
            "vital": int(chara.get("vital") or 0),
            "max_vital": int(chara.get("max_vital") or 100),
            "mood": int(chara.get("motivation") or 3),
            "sp": int(chara.get("skill_point") or 0),
            "fans": int(chara.get("fans") or 0),
            "has_ramonu": (30134 in support_ids),
            "stats": {
                "speed": (int(chara.get("speed") or 0), int(chara.get("max_speed") or 1200)),
                "stamina": (int(chara.get("stamina") or 0), int(chara.get("max_stamina") or 1200)),
                "power": (int(chara.get("power") or 0), int(chara.get("max_power") or 1200)),
                "guts": (int(chara.get("guts") or 0), int(chara.get("max_guts") or 1200)),
                "wiz": (int(chara.get("wiz") or 0), int(chara.get("max_wiz") or 1200)),
            },
            "facilities": _extract_facilities(self._state),
        }

        live = self._state.get("live_data_set")
        if isinstance(live, dict):
            perf = live.get("live_performance_info") if isinstance(live.get("live_performance_info"), dict) else {}
            telemetry["live"] = {
                "da": int(perf.get("dance") or 0),
                "pa": int(perf.get("passion") or 0),
                "vo": int(perf.get("vocal") or 0),
                "vi": int(perf.get("visual") or 0),
                "me": int(perf.get("mental") or 0),
                "mastered": len(live.get("master_live_id_array") or []),
            }

        venus = self._state.get("venus_data_set")
        if isinstance(venus, dict):
            v_map: dict[int, int] = {}
            for row in venus.get("venus_chara_info_array") or []:
                if isinstance(row, dict):
                    gid = int(row.get("chara_id") or 0)
                    if gid in GODDESS_LABELS:
                        v_map[gid] = int(row.get("venus_level") or 0)
            act_g = 0
            for eff in venus.get("venus_spirit_active_effect_info_array") or []:
                if isinstance(eff, dict):
                    gid = int(eff.get("chara_id") or 0)
                    if gid in GODDESS_LABELS:
                        act_g = gid
                        break
            spirits = [s for s in (venus.get("spirit_info_array") or []) if isinstance(s, dict) and 1 <= int(s.get("spirit_num") or 0) <= 15]
            telemetry["gm"] = {
                "levels": [v_map.get(9040, 0), v_map.get(9041, 0), v_map.get(9042, 0)],
                "active_goddess": GODDESS_LABELS.get(act_g, ""),
                "fragments": len(spirits),
            }

        self._emit("telemetry", data=telemetry)

    def _set_advice_locked(self, advice: Advice) -> None:
        self._last_advice = advice
        self._emit("advice", advice=advice)

    def _schedule_decision_locked(self, *, force: bool) -> None:
        chara = self._state.get("chara_info")
        if not isinstance(chara, dict):
            return

        # Check unsupported scenarios
        if self._scenario_id not in SUPPORTED_SCENARIOS:
            scen_name = SCENARIO_LABELS.get(self._scenario_id, f"Scenario {self._scenario_id}")
            self._set_advice_locked(
                Advice(
                    category="info",
                    headline=f"UNSUPPORTED SCENARIO: {scen_name}",
                    subline="Sweepy Brain supports Grand Live (3) and Grand Masters (5). Dumper stats & events still active.",
                )
            )
            return

        # Handle single-choice events locally without calling brain (mirrors MacroCareerRunner._drain_single_choice_events)
        events = self._state.get("unchecked_event_array") or []
        if isinstance(events, list) and events and isinstance(events[0], dict):
            ev = events[0]
            if not _is_multi_choice_event(ev):
                eid = int(ev.get("event_id") or 0)
                raw_sid = ev.get("story_id")
                sid = int(raw_sid) if isinstance(raw_sid, int) else (int(raw_sid) if isinstance(raw_sid, str) and raw_sid.isdigit() else 0)
                self._active_single_choice = (eid, sid)
                self._set_advice_locked(
                    Advice(
                        category="continue",
                        headline="CONTINUE EVENT (TAP THROUGH)",
                        subline=self.mdb.story_name(sid) if sid else f"Single-choice event #{eid}",
                        raw_op="single_choice",
                    )
                )
                return

        # If we already entered the exact race Sweepy recommended on this turn (and no multi-choice event),
        # keep the existing race advice without re-querying until race_out.
        cur_turn = int(chara.get("turn") or 0)
        if cur_turn != self._rejected_turn:
            self._rejected_skills.clear()
            self._rejected_turn = cur_turn
        rsi = self._state.get("race_start_info")
        if (
            not force
            and isinstance(rsi, dict)
            and rsi.get("program_id")
            and isinstance(self._last_advised_race, dict)
            and self._last_advised_race.get("turn") == cur_turn
            and self._last_advised_race.get("program_id") == int(rsi["program_id"])
        ):
            return

        advise_skills = bool(self.config.data.get("advise_skills", False))
        stripped = strip_career_state(self._state, scenario_id=self._scenario_id)
        if not advise_skills and isinstance(stripped.get("chara_info"), dict):
            stripped["chara_info"] = dict(stripped["chara_info"], skill_point=0)
        fp_src = dict(stripped)
        if not advise_skills:
            fp_src.pop("command_result", None)
            if isinstance(fp_src.get("chara_info"), dict):
                ci_fp = dict(fp_src["chara_info"])
                ci_fp.pop("skill_array", None)
                ci_fp.pop("skill_point", None)
                fp_src["chara_info"] = ci_fp
        fp = hashlib.sha256(
            json.dumps(fp_src, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if not force and fp == self._last_fingerprint:
            return
        self._last_fingerprint = fp

        brain = self._brain
        if brain is None or not brain.api_key:
            self._set_advice_locked(
                Advice(
                    category="error",
                    headline="NO SWEEPY API KEY",
                    subline="Paste your API key from mayano.top/sweepy or click 'Get Free Key'",
                )
            )
            return

        viewer_hash = self._ensure_viewer_hash()
        delta: dict[str, Any] = {
            "drained_stories": list(self._pending_drained_stories),
            "settled_races": list(self._pending_settled_races),
            "last_command": dict(self._last_command) if isinstance(self._last_command, dict) else None,
            "needs_post_square_reload": False,
            "rejected_programs": [],
            "rejected_commands": [],
            "rejected_squares": [],
        }
        if self._scenario_id == 5:
            delta["rejected_skills"] = list(self._rejected_skills)
            delta["rejected_wisdom"] = False

        req_mode = normalize_model_mode(self.config.data.get("mode"), DEFAULT_MODEL_MODE)
        # Parent Farmer is unlocked on Grand Masters (5); Grand Live (3) runs scoremaxxer
        eff_mode = req_mode if (req_mode == "parent_farmer" and self._scenario_id == 5) else DEFAULT_MODEL_MODE
        options: dict[str, Any] = {
            "burn_clocks": bool(self.config.data.get("burn_clocks", False)),
            "resume": bool(self._resume_pending),
            "scenario_id": int(self._scenario_id),
            "mode": eff_mode,
        }
        if eff_mode == "parent_farmer":
            valid_map = self.parent_catalog.valid_turn_programs or None
            options.update(
                build_parent_brain_options(
                    self.config.data.get("parent_config"),
                    valid_turn_programs=valid_map,
                )
            )
        self._resume_pending = False

        # Cancel any in-flight request for an older state
        if self._active_cancel is not None:
            self._active_cancel.set()
        cancel_ev = threading.Event()
        self._active_cancel = cancel_ev
        self._req_gen += 1
        my_gen = self._req_gen
        state_copy = dict(self._state)
        scen_id = self._scenario_id
        burn_clocks = bool(self.config.data.get("burn_clocks", False))
        mode_tag = "Parent Farmer" if eff_mode == "parent_farmer" else "Scoremaxxer"

        self._set_advice_locked(
            Advice(
                category="searching",
                headline="ASKING SWEEPY...",
                subline=f"Turn {cur_turn} · {SCENARIO_LABELS.get(scen_id, '')} · {mode_tag}",
            )
        )

        threading.Thread(
            target=self._run_decide_worker,
            args=(my_gen, cancel_ev, brain, viewer_hash, stripped, delta, options, state_copy, scen_id, cur_turn, burn_clocks, advise_skills),
            name=f"sweepy-decide-{my_gen}",
            daemon=True,
        ).start()

    @staticmethod
    def _extract_skill_buy_ids(decision: dict[str, Any]) -> tuple[bool, list[int]]:
        op = str(decision.get("op") or "").strip()
        params = decision.get("params") if isinstance(decision.get("params"), dict) else {}
        if op == "terminal_skills":
            raw_arr = (
                params.get("gain_skill_info_array")
                or params.get("skill_select_array")
                or params.get("skill_Select_array")
                or []
            )
        elif op == "rpc_step" and str(params.get("endpoint") or "").strip().endswith("/gain_skills"):
            payload = params.get("payload") if isinstance(params.get("payload"), dict) else {}
            raw_arr = (
                payload.get("gain_skill_info_array")
                or payload.get("skill_select_array")
                or payload.get("skill_Select_array")
                or []
            )
        else:
            return False, []

        ids: list[int] = []
        if isinstance(raw_arr, list):
            for item in raw_arr:
                if isinstance(item, dict) and item.get("skill_id"):
                    ids.append(int(item["skill_id"]))
                elif isinstance(item, int) and not isinstance(item, bool):
                    ids.append(int(item))
        return True, ids

    def _run_decide_worker(
        self,
        my_gen: int,
        cancel_ev: threading.Event,
        brain: BrainClient,
        viewer_hash: str,
        stripped: dict[str, Any],
        delta: dict[str, Any],
        options: dict[str, Any],
        state_snapshot: dict[str, Any],
        scen_id: int,
        turn: int,
        burn_clocks: bool,
        advise_skills: bool,
    ) -> None:
        def _is_stale() -> bool:
            with self._lock:
                return my_gen != self._req_gen or cancel_ev.is_set()

        def _on_wait(info: dict[str, Any]) -> None:
            if _is_stale():
                return
            elapsed_s = int(round(float(info.get("elapsed_ms") or 0) / 1000.0))
            q_depth = int(info.get("queue_depth") or 0)
            st_label = str(info.get("status") or "searching")
            sub = f"Queued (depth {q_depth}) · {elapsed_s}s" if (st_label == "queued" and q_depth > 0) else f"Searching optimal line · {elapsed_s}s"
            self._emit(
                "advice",
                advice=Advice(category="searching", headline="SWEEPY THINKING...", subline=sub),
            )

        decision: dict[str, Any] | None = None
        last_err: Exception | None = None
        did_session_reset = False
        cur_options = dict(options)
        cur_delta = dict(delta)
        rejected_skills = list(cur_delta.get("rejected_skills") or [])
        skill_skips = 0
        max_skill_skips = 12
        transient_retries = 0

        # Launch Stage-1 blind Second Brain in PARALLEL with Sweepy when mode/gate wants LLM review
        with self._lock:
            ev_view_snap = dict(self._last_event_view) if isinstance(self._last_event_view, dict) else None
        ind_result: list[dict[str, Any] | None] = [None]
        ind_thread: threading.Thread | None = None
        if (
            self.second_brain.should_prelaunch_llm(state_snapshot, ev_view_snap)
            and not isinstance(state_snapshot.get("single_mode_finish_common"), dict)
        ):
            def _ind_worker() -> None:
                ind_result[0] = self.second_brain.decide_independent(
                    state_snapshot,
                    self.mdb,
                    event_view=ev_view_snap,
                    cancel_event=cancel_ev,
                )

            ind_thread = threading.Thread(
                target=_ind_worker,
                name=f"second-brain-t{turn}",
                daemon=True,
            )
            ind_thread.start()

        while True:
            if _is_stale():
                return
            if scen_id == 5:
                cur_delta["rejected_skills"] = list(rejected_skills)
            try:
                candidate = brain.decide(
                    viewer_hash,
                    stripped,
                    cur_delta,
                    cur_options,
                    scenario_id=scen_id,
                    on_wait=_on_wait if scen_id == 5 else None,
                    cancel_event=cancel_ev,
                )
            except BrainCancelledError:
                return
            except BrainAPIError as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                code = getattr(exc, "code", None)

                if status == 409 and code == "career_complete":
                    try:
                        brain.close_career(viewer_hash, scenario_id=scen_id)
                    except Exception:
                        pass
                    if _is_stale():
                        return
                    bundle = (
                        terminal_skill_bundle(state_snapshot.get("chara_info"))
                        if (advise_skills and cur_options.get("mode") != "parent_farmer")
                        else []
                    )
                    if bundle:
                        names = [self.mdb.skill_name(b["skill_id"]) for b in bundle]
                        adv = Advice(
                            category="finish",
                            headline="CAREER COMPLETE · BUY FINAL SKILLS",
                            subline=", ".join(names[:6]) + (f" (+{len(names) - 6} more)" if len(names) > 6 else ""),
                            extra_lines=names,
                            raw_op="career_complete",
                        )
                    else:
                        adv = Advice(
                            category="finish",
                            headline="CAREER COMPLETE!",
                            subline="Finish your career on the final screen",
                            raw_op="career_complete",
                        )
                    with self._lock:
                        if not _is_stale():
                            self.second_brain.record_run_summary(state_snapshot, self.mdb, completed=True)
                            self._set_advice_locked(adv)
                            self._emit("log", message=f"T{turn}: Career complete")
                    return

                if status in (502, 504) and transient_retries < 2:
                    transient_retries += 1
                    cancel_ev.wait(timeout=1.2)
                    continue

                if not did_session_reset and (
                    (status == 422 and code == "stat_regression")
                    or (status == 429 and code == "probe_cap")
                ):
                    did_session_reset = True
                    try:
                        brain.close_career(viewer_hash, scenario_id=scen_id)
                    except Exception:
                        pass
                    cur_options = dict(cur_options, resume=True)
                    cancel_ev.wait(timeout=0.5)
                    continue

                break
            except Exception as exc:
                last_err = exc
                break

            # If skill advice is disabled and the brain returned a skill buy, reject those skills and re-ask!
            is_skill_buy, skill_ids = self._extract_skill_buy_ids(candidate)
            if not advise_skills and is_skill_buy:
                added_new = False
                for sid in skill_ids:
                    if sid not in rejected_skills:
                        rejected_skills.append(sid)
                        added_new = True
                if scen_id == 5 and added_new and skill_skips < max_skill_skips:
                    skill_skips += 1
                    # Consume one-shot delta fields after the first accepted server roundtrip
                    cur_delta = dict(
                        cur_delta,
                        drained_stories=[],
                        settled_races=[],
                        last_command=None,
                        rejected_skills=list(rejected_skills),
                    )
                    cur_options = dict(cur_options, resume=False)
                    self._emit(
                        "advice",
                        advice=Advice(
                            category="searching",
                            headline="SKIPPING SKILL BUY...",
                            subline=f"Asking Sweepy for non-skill action (T{turn})",
                        ),
                    )
                    continue
                # Could not get a non-skill action (e.g. final screen terminal_skills)
                with self._lock:
                    if not _is_stale():
                        self._pending_drained_stories.clear()
                        self._pending_settled_races.clear()
                        self._last_command = None
                        self._rejected_skills = list(rejected_skills)
                        adv = Advice(
                            category="finish" if turn >= 78 else "info",
                            headline="FINISH CAREER" if turn >= 78 else "PROCEED (SKILL BUY SKIPPED)",
                            subline="Skill advice is disabled — pick skills yourself or continue",
                            raw_op="skill_skipped",
                        )
                        self._set_advice_locked(adv)
                        self._emit("brain_status", status="ready", detail=f"T{turn} OK")
                return

            decision = candidate
            break

        if _is_stale():
            return

        if decision is None:
            err_msg = str(last_err or "Unknown Sweepy error")
            with self._lock:
                if not _is_stale():
                    self._set_advice_locked(
                        Advice(category="error", headline="SWEEPY SERVER ERROR", subline=err_msg)
                    )
                    self._emit("brain_status", status="error", detail=err_msg[:90])
                    self._emit("log", message=f"T{turn}: ERROR {err_msg}")
            return

        # Success — consume pending deltas only if we're still the latest generation
        with self._lock:
            if _is_stale():
                return
            self._pending_drained_stories.clear()
            self._pending_settled_races.clear()
            self._last_command = None
            if scen_id == 5:
                self._rejected_skills = list(rejected_skills)

            op = decision.get("op")
            params = decision.get("params") or {}
            if op in ("race_macro", "race_resume_macro"):
                pid = int(
                    params.get("program_id")
                    or (state_snapshot.get("race_start_info") or {}).get("program_id")
                    or (state_snapshot.get("chara_info") or {}).get("race_program_id")
                    or 0
                )
                if pid > 0:
                    self._last_advised_race = {
                        "turn": turn,
                        "program_id": pid,
                        "mandatory": bool(params.get("mandatory", False)),
                        "target_rank": int(params.get("target_rank") or 18),
                    }
            elif op == "venus_race_macro":
                self._last_advised_race = {
                    "turn": turn,
                    "program_id": 0,
                    "mandatory": bool(burn_clocks),
                    "target_rank": 1 if burn_clocks else 18,
                }

            adv = format_decision(decision, state_snapshot, self.mdb, burn_clocks=burn_clocks)
            if ev_view_snap is None and isinstance(self._last_event_view, dict):
                ev_view_snap = dict(self._last_event_view)
            waiting_on_ind = (
                ind_thread is not None
                and ind_thread.is_alive()
                and adv.category not in ("continue", "searching", "error", "finish", "info")
            )
            if waiting_on_ind:
                self._emit(
                    "advice",
                    advice=Advice(
                        category="searching",
                        headline=f"SWEEPY: {adv.headline}",
                        subline=f"Waiting for parallel {self.second_brain.llm_backend_label()} pick...",
                    ),
                )

        # Wait for the parallel blind Second Brain pick, OR run post-check if agy_smart flagged Sweepy's pick
        if ind_thread is not None and adv.category not in ("continue", "searching", "error", "finish", "info"):
            while ind_thread.is_alive():
                if _is_stale():
                    return
                ind_thread.join(timeout=0.15)
        elif ind_thread is None and self.second_brain.should_postcheck_sweepy(adv, state_snapshot):
            if not _is_stale():
                self._emit(
                    "advice",
                    advice=Advice(
                        category="searching",
                        headline=f"SWEEPY: {adv.headline}",
                        subline=f"Smart-check triggered — consulting {self.second_brain.llm_backend_label()}...",
                    ),
                )
                ind_result[0] = self.second_brain.decide_independent(
                    state_snapshot,
                    self.mdb,
                    event_view=ev_view_snap,
                    cancel_event=cancel_ev,
                )

        if _is_stale():
            return

        def _on_conflict_preview(preview_adv: Advice) -> None:
            if not _is_stale():
                self._emit("advice", advice=preview_adv)

        # Stage 2: Reconcile Sweepy vs blind Second Brain (instant on consensus; Stage-2 resolution on conflict!)
        final_adv, sb_log = self.second_brain.reconcile(
            adv,
            decision,
            ind_result[0],
            state_snapshot,
            self.mdb,
            event_view=ev_view_snap,
            cancel_event=cancel_ev,
            on_conflict_preview=_on_conflict_preview,
        )

        with self._lock:
            if _is_stale():
                return
            self._set_advice_locked(final_adv)
            self._emit("brain_status", status="ready", detail=f"T{turn} OK")
            self._emit("log", message=f"T{turn}: {final_adv.headline}" + (f" — {final_adv.subline}" if final_adv.subline else ""))
            if sb_log:
                self._emit("log", message=f"T{turn}: [{sb_log}]")

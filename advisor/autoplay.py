from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from advisor.config import AdvisorConfig, PROJECT_ROOT
from advisor.formatter import Advice
from advisor.second_brain import _extract_json_object, find_agy_binary, resolve_agy_model
from advisor.vision import (
    detect_event_choice_centers,
    find_green_buttons,
    find_text_match_in_pane,
)
from advisor.win_input import (
    Rect,
    click_screen,
    compute_play_pane,
    find_game_window,
    focus_window,
    grab_bgr,
    is_failsafe_corner,
    poll_f8_pressed,
    scroll_screen,
)

# Normalized coordinates inside the 9:16 Career play pane (0..1, 0..1)
# Verified against Steam PC Global Umamusume layout (both portrait and 16:9 landscape left-pane)
HOME_POINTS_GM: dict[str, tuple[float, float]] = {
    "rest": (0.17, 0.785),
    "training": (0.50, 0.785),
    "skills": (0.83, 0.785),
    "infirmary": (0.16, 0.885),
    "recreation": (0.39, 0.885),
    "wisdom": (0.615, 0.885),
    "wisdom_raceday": (0.82, 0.84),
    "races": (0.84, 0.885),
    "mandatory_race": (0.50, 0.84),
}

HOME_POINTS_GL: dict[str, tuple[float, float]] = {
    "rest": (0.17, 0.785),
    "training": (0.50, 0.785),
    "skills": (0.83, 0.785),
    "infirmary": (0.17, 0.885),
    "recreation": (0.50, 0.885),
    "races": (0.83, 0.885),
    "concert": (0.50, 0.785),
    "mandatory_race": (0.50, 0.84),
}

SUMMER_HOME_POINTS: dict[str, tuple[float, float]] = {
    "rest": (0.17, 0.785),
    "recreation": (0.17, 0.785),
    "training": (0.50, 0.785),
    "skills": (0.83, 0.785),
    "wisdom": (0.615, 0.885),
    "wisdom_raceday": (0.82, 0.84),
    "races": (0.84, 0.885),
    "mandatory_race": (0.50, 0.84),
}

# Calibrated from live 1920x1080 recording (008_t02_ps1_after_click.jpg)
TRAINING_FACILITY_POINTS: dict[str, tuple[float, float]] = {
    "speed": (0.145, 0.815),
    "stamina": (0.32, 0.835),
    "power": (0.495, 0.835),
    "guts": (0.675, 0.835),
    "wiz": (0.85, 0.835),
}

# Fallback normalized Y positions for event choices (calibrated from live gridded screenshots)
EVENT_CHOICE_FALLBACK_Y: dict[int, tuple[float, ...]] = {
    2: (0.595, 0.698),
    3: (0.495, 0.595, 0.695),
    4: (0.42, 0.51, 0.60, 0.69),
    5: (0.36, 0.44, 0.52, 0.60, 0.69),
}

# Running style popup buttons (1=Front, 2=Pace, 3=Late, 4=End — left-to-right is End, Late, Pace, Front in-game!)
RUNNING_STYLE_POINTS: dict[int, tuple[float, float]] = {
    4: (0.17, 0.56),  # End Closer
    3: (0.39, 0.56),  # Late Surger
    2: (0.61, 0.56),  # Pace Chaser
    1: (0.83, 0.56),  # Front Runner
}

NEUTRAL_TAP_POINT: tuple[float, float] = (0.50, 0.34)
STRATEGY_BTN_POINT: tuple[float, float] = (0.835, 0.585)
SEE_RESULTS_POINT: tuple[float, float] = (0.39, 0.925)
VENUS_RACE_BTN_POINT: tuple[float, float] = (0.66, 0.85)
RACE_SKIP_POINT: tuple[float, float] = (0.94, 0.955)
MODAL_CLOSE_LEFT: tuple[float, float] = (0.28, 0.65)
INSIGHT_TREE_CLOSE_LEFT: tuple[float, float] = (0.28, 0.92)
MODAL_CONFIRM_RIGHT: tuple[float, float] = (0.71, 0.65)
RACE_DETAILS_CONFIRM: tuple[float, float] = (0.72, 0.72)
WISDOM_ABSORB_TREE: tuple[float, float] = (0.715, 0.922)
WISDOM_ABSORB_CONFIRM: tuple[float, float] = (0.715, 0.714)
BOTTOM_CENTER_CTA: tuple[float, float] = (0.50, 0.91)

# Grand Masters "Choose Recreation Partner" card Y centers (verified from gridded live screenshot)
GM_OUTING_PARTNER_Y: dict[int, float] = {
    9040: 0.145,  # Darley Arabian
    9041: 0.255,  # Godolphin Barb
    9042: 0.365,  # Byerley Turk
}

AUTO_PAUSE_CATEGORIES = frozenset({"finish", "skills", "evolve", "minigame", "error", "info"})


def _draw_normalized_grid(bgr: np.ndarray) -> np.ndarray:
    """Overlay a subtle 10x10 normalized coordinate grid (0.1..0.9) to boost multimodal click accuracy."""
    out = bgr.copy()
    h, w = out.shape[:2]
    if h < 100 or w < 100:
        return out
    overlay = out.copy()
    for step in range(1, 10):
        frac = step / 10.0
        px = int(round(frac * w))
        py = int(round(frac * h))
        cv2.line(overlay, (px, 0), (px, h), (255, 220, 60), 1)
        cv2.line(overlay, (0, py), (w, py), (255, 220, 60), 1)
    cv2.addWeighted(overlay, 0.30, out, 0.70, 0, out)
    for step in range(1, 10):
        frac = step / 10.0
        px = int(round(frac * w))
        py = int(round(frac * h))
        lbl = f".{step}"
        cv2.putText(out, lbl, (max(2, px - 10), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, lbl, (max(2, px - 10), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, lbl, (4, min(h - 4, py + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, lbl, (4, min(h - 4, py + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


class AutoPlayer:
    """
    Frida-synchronized UI Auto-Player driven by Sweepy Advisor recommendations.
    - Off by default; toggle with F8 or the overlay's AUTOPLAY button.
    - Uses Win32 SendInput + OpenCV green-CTA / event-bar detection + optional EasyOCR race matching.
    - Never clicks over the Sweepy Advisor overlay window; immediately pauses on F8 or (0,0) fail-safe.
    """

    def __init__(
        self,
        config: AdvisorConfig,
        on_log: Callable[[str], None] | None = None,
        on_state_change: Callable[[bool, str], None] | None = None,
        get_overlay_rect: Callable[[], Rect | None] | None = None,
    ) -> None:
        self.config = config
        self.on_log = on_log
        self.on_state_change = on_state_change
        self.get_overlay_rect = get_overlay_rect

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._enabled: bool = bool(config.data.get("autoplay_enabled", False))
        self._dry_run: bool = bool(config.data.get("autoplay_dry_run", False))
        self._scenario_id: int = 5
        self._turn: int = 0
        self._sp: int = 0
        self._has_ramonu: bool = False
        self._career_id: int = 0
        self._ramonu_paused_career: int = -1
        self._state_gen: int = 0
        self._pending_advice: Advice | None = None
        self._pending_gen: int = 0
        self._last_acted_gen: int = -1
        self._last_action_ts: float = 0.0
        self._last_exec_start_ts: float = 0.0
        self._watchdog_nudges: int = 0
        self._trace_log_path: Path | None = None

        self._worker = threading.Thread(target=self._run_loop, name="sweepy-autoplay", daemon=True)
        self._hotkey_thread = threading.Thread(target=self._hotkey_loop, name="sweepy-f8", daemon=True)
        self._worker.start()
        self._hotkey_thread.start()

    def _trace(self, event_type: str, **fields: Any) -> None:
        """Append a structured JSONL telemetry record to snapshots/autoplay_logs/autoplay_<ts>.jsonl."""
        try:
            with self._lock:
                if self._trace_log_path is None:
                    log_dir = PROJECT_ROOT / "snapshots" / "autoplay_logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
                    self._trace_log_path = log_dir / f"autoplay_{ts}.jsonl"
                path = self._trace_log_path
                rec: dict[str, Any] = {
                    "ts": datetime.now().isoformat(timespec="milliseconds"),
                    "event": event_type,
                    "turn": self._turn,
                    "gen": self._state_gen,
                    "enabled": self._enabled,
                    "dry_run": self._dry_run,
                }
            rec.update(fields)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def dry_run(self) -> bool:
        with self._lock:
            return self._dry_run

    def _log(self, msg: str) -> None:
        if callable(self.on_log):
            try:
                self.on_log(f"[Auto] {msg}")
            except Exception:
                pass

    def _notify_state(self, reason: str = "") -> None:
        if callable(self.on_state_change):
            try:
                self.on_state_change(self._enabled, reason)
            except Exception:
                pass

    def set_enabled(self, enabled: bool, reason: str = "") -> None:
        with self._lock:
            changed = self._enabled != bool(enabled)
            self._enabled = bool(enabled)
            if self._enabled:
                self._last_acted_gen = -1  # Allow acting on current advice immediately
                self._wake_event.set()
        if changed or reason:
            status = "ON" + (" (DRY-RUN)" if self._dry_run else "") if self._enabled else "OFF"
            self._log(f"Autoplay {status}" + (f" — {reason}" if reason else ""))
            self._trace("toggle", status=status, reason=reason)
            self._notify_state(reason)

    def set_dry_run(self, dry_run: bool) -> None:
        with self._lock:
            self._dry_run = bool(dry_run)
        self.config.update(autoplay_dry_run=self._dry_run)
        self._log(f"Dry-run {'ON (logs clicks only)' if self._dry_run else 'OFF (live clicks)'}")
        self._notify_state()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    # ------------------------------------------------------------------
    # Engine hooks (called from AdvisorEngine events)
    # ------------------------------------------------------------------
    def on_engine_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "telemetry":
            t = ev.get("data") or {}
            with self._lock:
                self._scenario_id = int(t.get("scenario_id") or self._scenario_id)
                self._turn = int(t.get("turn") or self._turn)
                self._sp = int(t.get("sp") or 0)
                self._has_ramonu = bool(t.get("has_ramonu", self._has_ramonu))
                cid = int(t.get("single_mode_chara_id") or 0)
                if cid > 0 and cid != self._career_id:
                    self._career_id = cid
                self._state_gen += 1
                self._watchdog_nudges = 0
        elif etype == "advice":
            adv = ev.get("advice")
            if not isinstance(adv, Advice):
                return
            advance_ms: int | None = None
            prev_nudges = 0
            with self._lock:
                if self._enabled and self._last_exec_start_ts > 0 and self._last_acted_gen == self._pending_gen:
                    advance_ms = int((time.monotonic() - self._last_exec_start_ts) * 1000)
                    prev_nudges = self._watchdog_nudges
                self._state_gen += 1
                self._pending_advice = adv
                self._pending_gen = self._state_gen
                self._watchdog_nudges = 0
                self._wake_event.set()
            if self._enabled:
                self._trace(
                    "advice",
                    category=adv.category,
                    headline=adv.headline,
                    raw_op=adv.raw_op,
                    action=adv.action,
                    prev_advance_ms=advance_ms,
                    prev_nudges=prev_nudges,
                )

    # ------------------------------------------------------------------
    # Calibration / visual preview helper
    # ------------------------------------------------------------------
    def save_calibration_preview(self) -> tuple[bool, str]:
        """Capture live game window, draw detected play pane & click targets, save PNG."""
        found = find_game_window(self.config.data["process_name"])
        if found is None:
            return False, f"Game window ({self.config.data['process_name']}) not found or minimized"
        _hwnd, client_rect = found
        pane = self._resolve_pane(client_rect)
        bgr = grab_bgr(client_rect)
        if bgr is None:
            return False, "Failed to capture game window"

        ox, oy = pane.x - client_rect.x, pane.y - client_rect.y
        cv2.rectangle(bgr, (ox, oy), (ox + pane.w, oy + pane.h), (0, 255, 255), 2)

        pts = dict(HOME_POINTS_GM if self._scenario_id == 5 else HOME_POINTS_GL)
        for name, (nx, ny) in pts.items():
            px, py = int(ox + nx * pane.w), int(oy + ny * pane.h)
            cv2.circle(bgr, (px, py), 7, (0, 255, 0), -1)
            cv2.putText(bgr, name, (px - 22, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        for name, (nx, ny) in TRAINING_FACILITY_POINTS.items():
            px, py = int(ox + nx * pane.w), int(oy + ny * pane.h)
            cv2.circle(bgr, (px, py), 5, (255, 200, 0), 2)
            cv2.putText(bgr, name[:3], (px - 12, py + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1, cv2.LINE_AA)

        tx, ty = int(ox + NEUTRAL_TAP_POINT[0] * pane.w), int(oy + NEUTRAL_TAP_POINT[1] * pane.h)
        cv2.circle(bgr, (tx, ty), 6, (255, 100, 255), 2)
        cv2.putText(bgr, "tap", (tx + 8, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 255), 1, cv2.LINE_AA)

        out_path = PROJECT_ROOT / "calibration_preview.png"
        cv2.imwrite(str(out_path), bgr)
        try:
            os.startfile(str(out_path))  # type: ignore[attr-defined]
        except Exception:
            pass
        return True, f"Saved {out_path} (window {client_rect.w}x{client_rect.h}, pane {pane.w}x{pane.h})"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _resolve_pane(self, client_rect: Rect) -> Rect:
        override = self.config.data.get("autoplay_pane_override")
        if isinstance(override, (list, tuple)) and len(override) == 4:
            try:
                fx, fy, fw, fh = (float(v) for v in override)
                if 0.0 <= fx < 1.0 and 0.0 <= fy < 1.0 and 0.1 <= fw <= 1.0 and 0.1 <= fh <= 1.0:
                    return Rect(
                        int(round(client_rect.x + fx * client_rect.w)),
                        int(round(client_rect.y + fy * client_rect.h)),
                        int(round(fw * client_rect.w)),
                        int(round(fh * client_rect.h)),
                    )
            except (TypeError, ValueError):
                pass
        return compute_play_pane(client_rect)

    def _hotkey_loop(self) -> None:
        # Drain any stale F8 press before starting
        poll_f8_pressed()
        while not self._stop_event.is_set():
            try:
                if poll_f8_pressed():
                    self.set_enabled(not self.enabled, reason="F8 hotkey")
                if self.enabled and is_failsafe_corner():
                    self.set_enabled(False, reason="Mouse fail-safe corner (0,0)")
            except Exception:
                pass
            self._stop_event.wait(timeout=0.12)

    def _still_valid(self, my_gen: int) -> bool:
        if self._stop_event.is_set() or not self.enabled:
            return False
        if is_failsafe_corner():
            self.set_enabled(False, reason="Mouse fail-safe corner (0,0)")
            return False
        with self._lock:
            return self._state_gen == my_gen

    def _sleep_check(self, seconds: float, my_gen: int) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self._still_valid(my_gen):
                return False
            time.sleep(min(0.08, max(0.0, end - time.monotonic())))
        return self._still_valid(my_gen)

    def _click_norm(self, hwnd: int, pane: Rect, nx: float, ny: float, label: str) -> bool:
        sx, sy = pane.to_screen(nx, ny)
        if callable(self.get_overlay_rect):
            ov_rect = self.get_overlay_rect()
            if ov_rect is not None and ov_rect.contains(sx, sy):
                self._log(f"SKIPPED '{label}' ({sx},{sy}) — covered by Sweepy overlay! Move overlay aside.")
                self._trace("click", label=label, nx=round(nx, 3), ny=round(ny, 3), sx=sx, sy=sy, skipped="overlay_overlap")
                self.set_enabled(False, reason="Overlay covers click target")
                return False
        if self._dry_run:
            self._log(f"[DRY-RUN] Would click {label} at ({sx}, {sy}) [norm {nx:.2f},{ny:.2f}]")
            self._trace("click", label=label, nx=round(nx, 3), ny=round(ny, 3), sx=sx, sy=sy)
            return True
        focus_window(hwnd)
        time.sleep(0.08)
        cx, cy = click_screen(sx, sy)
        self._log(f"Clicked {label} ({cx}, {cy})")
        self._trace("click", label=label, nx=round(nx, 3), ny=round(ny, 3), sx=cx, sy=cy)
        return True

    # ------------------------------------------------------------------
    # Main execution loop
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.4)
            self._wake_event.clear()

            with self._lock:
                if not self._enabled:
                    continue
                adv = self._pending_advice
                gen = self._pending_gen
                if adv is None:
                    continue
                if adv.category == "searching":
                    continue
                if gen == self._last_acted_gen:
                    # Gentle idle/animation watchdog: if game didn't advance after acting
                    # (e.g. Trophy/Fan/Inspiration popup or cutscene), nudge green CTA or tap!
                    idle_elapsed = time.monotonic() - self._last_action_ts
                    if self._last_action_ts > 0 and idle_elapsed >= 5.0:
                        if self._watchdog_nudges >= 8:
                            self.set_enabled(False, reason="Idle watchdog: screen did not advance")
                            continue
                        self._watchdog_nudges += 1
                        self._last_action_ts = time.monotonic()
                        nudges = self._watchdog_nudges
                    else:
                        continue
                else:
                    nudges = 0
                    self._last_acted_gen = gen
                    self._last_action_ts = time.monotonic()
                    self._watchdog_nudges = 0
                scen_id = self._scenario_id
                turn = self._turn
                sp_now = self._sp
                has_ramonu = self._has_ramonu
                career_id = self._career_id
                ramonu_done = (self._ramonu_paused_career == career_id)

            if nudges > 0:
                self._run_watchdog_step(nudges, adv, gen, scen_id, turn)
                continue

            if adv.category in AUTO_PAUSE_CATEGORIES:
                self.set_enabled(False, reason=f"Manual step: {adv.headline}")
                continue

            # Optional one-time pit-stop for Mejiro Ramonu SSR TE velocity skill purchases
            if (
                has_ramonu
                and not ramonu_done
                and turn >= 12
                and sp_now >= 240
                and adv.category in ("training", "rest", "outing", "disagree")
            ):
                with self._lock:
                    self._ramonu_paused_career = career_id
                self.set_enabled(
                    False,
                    reason=f"Ramonu TE pit-stop (T{turn}, {sp_now} SP) — buy velocity skills then press F8!",
                )
                continue

            delay = float(self.config.data.get("autoplay_delay", 0.55))
            if not self._sleep_check(delay, gen):
                continue

            found = find_game_window(self.config.data["process_name"])
            if found is None:
                self._log(f"Game window not found ({self.config.data['process_name']}); pausing.")
                self.set_enabled(False, reason="Game window not visible")
                continue

            hwnd, client_rect = found
            pane = self._resolve_pane(client_rect)

            try:
                t_exec = time.monotonic()
                with self._lock:
                    self._last_exec_start_ts = t_exec
                self._execute_advice(hwnd, pane, adv, gen, scen_id, turn)
                with self._lock:
                    if self._state_gen == gen:
                        self._last_action_ts = time.monotonic()
                self._trace(
                    "execute_done",
                    kind=str((adv.action or {}).get("kind") or adv.category),
                    headline=adv.headline,
                    elapsed_ms=int((time.monotonic() - t_exec) * 1000),
                    still_waiting=self._still_valid(gen),
                )
            except Exception as exc:
                self._log(f"Error executing {adv.headline}: {exc}")
                self._trace("error", headline=adv.headline, error=str(exc))
                self.set_enabled(False, reason="Execution error")

    def _home_map(self, scen_id: int, turn: int, is_summer: bool = False) -> dict[str, tuple[float, float]]:
        if is_summer or (37 <= turn <= 40) or (61 <= turn <= 64):
            return SUMMER_HOME_POINTS
        return HOME_POINTS_GM if scen_id == 5 else HOME_POINTS_GL

    def _click_green_or_fallback(
        self,
        hwnd: int,
        pane: Rect,
        fallback: tuple[float, float],
        label: str,
        *,
        y_min: float = 0.55,
        y_max: float = 0.98,
        pick_rightmost: bool = True,
    ) -> bool:
        bgr = grab_bgr(pane)
        btns = find_green_buttons(bgr, y_min=y_min, y_max=y_max) if bgr is not None else []
        if btns:
            chosen = max(btns, key=lambda b: b[0]) if pick_rightmost else btns[-1]
            return self._click_norm(hwnd, pane, chosen[0], chosen[1], f"{label} [green]")
        return self._click_norm(hwnd, pane, fallback[0], fallback[1], f"{label} [fallback]")

    def _dismiss_blocking_modal_if_present(self, hwnd: int, pane: Rect, gen: int) -> bool:
        """
        If a "Wisdom Acquired!" modal (green Confirm on right at y~0.60-0.69) or the
        Insight Tree screen (green Absorb on right at y~0.87-0.95) is open while we want
        a non-wisdom Home action, click its left "Close" button so Home is accessible.
        """
        bgr = grab_bgr(pane)
        if bgr is None:
            return True
        modal_btns = [
            b for b in find_green_buttons(bgr, y_min=0.59, y_max=0.70)
            if b[0] >= 0.55
        ]
        if modal_btns:
            if not self._click_norm(hwnd, pane, MODAL_CLOSE_LEFT[0], MODAL_CLOSE_LEFT[1], "Dismiss Modal (Close)"):
                return False
            return self._sleep_check(0.55, gen)
        tree_btns = [
            b for b in find_green_buttons(bgr, y_min=0.87, y_max=0.95)
            if b[0] >= 0.58
        ]
        if tree_btns and not self._is_home_rest_visible(bgr):
            if not self._click_norm(hwnd, pane, INSIGHT_TREE_CLOSE_LEFT[0], INSIGHT_TREE_CLOSE_LEFT[1], "Close Insight Tree"):
                return False
            return self._sleep_check(0.55, gen)
        return True

    def _ask_agy_vision_recovery(
        self,
        bgr: np.ndarray,
        adv: Advice,
        turn: int,
        *,
        context_note: str = "",
    ) -> dict[str, Any] | None:
        """
        Save a gridded screenshot of the stuck 9:16 play pane and ask local `agy` CLI
        to identify what screen we are on and return the exact normalized (x, y) click
        (or 'scroll_down' / 'wait' / 'pause').
        """
        agy_bin = find_agy_binary()
        if not agy_bin:
            return None

        vision_dir = PROJECT_ROOT / "snapshots" / "vision_recovery"
        try:
            vision_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            img_path = vision_dir / f"stuck_t{turn:02d}_{ts}.jpg"
            gridded = _draw_normalized_grid(bgr)
            cv2.imwrite(str(img_path), gridded, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        except Exception as exc:
            self._log(f"Vision recovery failed saving screenshot: {exc}")
            return None

        model = resolve_agy_model(self.config.data.get("second_brain_model") or "gemini-4-hydrogen-low")
        act_json = json.dumps(adv.action or {}, ensure_ascii=False)
        prompt = (
            f"Umamusume Autoplay is stuck on Turn {turn}. "
            f"Desired advice: {adv.headline} (category={adv.category}, action={act_json}). "
            f"{context_note}\n"
            f"Read the screenshot at {img_path} (it has a cyan normalized coordinate grid from 0.0 to 1.0 on both x and y axes).\n"
            "Decide the SINGLE safest next UI action to progress toward the desired advice:\n"
            "- If a popup/modal blocks the desired action: click 'Confirm'/'Absorb'/'OK'/'Next' if it matches the desired advice, "
            "or 'Close'/'Cancel' if we want to dismiss it and return to Home.\n"
            "- If a race is running or showing the race intro/cutscene: ALWAYS click the circular Skip Race ('>>|') button in the bottom-right corner at x=0.94, y=0.955 (do NOT return 'wait' when Skip Race is visible!).\n"
            "- If on the Pre-Race Paddock screen showing 'View Results' (left) and 'Race' (right): ALWAYS click 'View Results' at x=0.39, y=0.925 (NEVER click 'Race'!).\n"
            "- If on the Growth Race / WBC / SWBC / Grand Masters screen showing 'Skills' (left) and 'GR'/'Race Day' (right): click the right 'GR' button at x=0.66, y=0.85 (NEVER click 'Skills'!).\n"
            "- If we are on a cutscene/trophy/fans/inspiration/reward screen: click the green Next/Close button or neutral top-center.\n"
            "- If we need to scroll a list (e.g. Races list) to find the target item: return action='scroll_down' at x=0.50, y=0.65.\n"
            "- If a loading spinner or mid-training animation is clearly playing: return action='wait'.\n"
            "- SAFETY: NEVER click Skills, Buy, Alarm Clock, Give Up, Retire, or Reset. "
            "If human intervention is needed (Alarm Clock, Skill screen, Career complete, Network error, or risky unknown modal), return action='pause'.\n"
            'Reply ONLY with a single raw JSON object: {"action": "click"|"scroll_down"|"wait"|"pause", "x": 0.50, "y": 0.85, "label": "short button name", "reason": "short 1-sentence reason"}'
        )

        cmd = [
            agy_bin,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--model",
            model,
            "--disable-slash-commands",
            "--mode",
            "auto",
            "--add-dir",
            str(vision_dir),
            "--print-timeout",
            "25s",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=creationflags,
            )
        except Exception as exc:
            self._log(f"AGY Vision Recovery error: {exc}")
            return None

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        raw_out = (proc.stdout or "").strip()
        outer = _extract_json_object(raw_out) if raw_out else None
        resp_text = str(outer.get("response") or "") if isinstance(outer, dict) else raw_out
        parsed = _extract_json_object(resp_text) if resp_text else None
        if not isinstance(parsed, dict):
            self._log(f"AGY Vision Recovery returned non-JSON ({elapsed_ms}ms)")
            return None

        parsed["_latency_ms"] = elapsed_ms
        parsed["_image"] = str(img_path)
        try:
            log_line = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "turn": turn,
                "advice": adv.headline,
                "image": img_path.name,
                "latency_ms": elapsed_ms,
                "decision": {k: v for k, v in parsed.items() if not k.startswith("_")},
            }
            with (vision_dir / "vision_log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(log_line, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return parsed

    def _is_home_rest_visible(self, bgr: np.ndarray | None) -> bool:
        """Detect the green Rest oval at top-left of the Home button grid (~0.16, 0.77)."""
        if bgr is None:
            return False
        btns = find_green_buttons(bgr, y_min=0.72, y_max=0.83)
        return any(0.06 <= b[0] <= 0.27 for b in btns)

    def _is_paddock_screen(self, bgr: np.ndarray | None) -> bool:
        """Detect Pre-Race Paddock: green 'Race' at (0.61, 0.925) + green Strategy 'Change' at (0.835, 0.585)."""
        if bgr is None:
            return False
        bottom_btns = find_green_buttons(bgr, y_min=0.87, y_max=0.96, min_width_frac=0.14)
        has_paddock_race = any(0.54 <= b[0] <= 0.70 for b in bottom_btns)
        if not has_paddock_race:
            return False
        strat_btns = find_green_buttons(bgr, y_min=0.53, y_max=0.66, min_width_frac=0.10)
        return any(0.72 <= b[0] <= 0.95 for b in strat_btns)

    def _run_watchdog_step(self, nudges: int, adv: Advice, gen: int, scen_id: int, turn: int) -> None:
        """
        Handle stuck screens when no new Frida packet arrives after acting:
        - Nudge #1: smart 0-token retry of the intended advice (catches late event bars / swallowed entry clicks).
        - Nudge #2, #4, #6: escalate screenshot to AGY Vision Recovery for pixel-accurate unsticking!
        - Nudge #3, #5, #7: safe OpenCV green CTA (excluding Home's Rest x<0.25 and bottom Skip/Quick y>0.94) or tap.
        """
        found = find_game_window(self.config.data["process_name"])
        if found is None:
            return
        hwnd, client_rect = found
        pane = self._resolve_pane(client_rect)
        bgr = grab_bgr(pane)
        if bgr is None:
            return

        if nudges == 1:
            self._log(f"Watchdog #1: retrying {adv.headline}...")
            self._trace("watchdog", nudge=nudges, mode="retry", headline=adv.headline)
            try:
                self._execute_advice(hwnd, pane, adv, gen, scen_id, turn)
            except Exception as exc:
                self._log(f"Watchdog retry error: {exc}")
            with self._lock:
                if self._state_gen == gen:
                    self._last_action_ts = time.monotonic()
            return

        if nudges in (2, 4, 6):
            self._log(f"Stuck ({nudges} nudges) — forwarding screenshot to AGY Vision Recovery...")
            self._trace("watchdog", nudge=nudges, mode="vision_start", headline=adv.headline)
            res = self._ask_agy_vision_recovery(
                bgr,
                adv,
                turn,
                context_note=f"No Frida state change after {nudges} watchdog nudges.",
            )
            # Re-verify screen didn't already advance while AGY was looking at the screenshot!
            if not self._still_valid(gen):
                self._log("Game advanced while AGY Vision was analyzing — skipping stale vision click.")
                self._trace("watchdog", nudge=nudges, mode="vision_stale", headline=adv.headline)
                return
            if isinstance(res, dict):
                v_act = str(res.get("action") or "").strip().lower()
                v_label = str(res.get("label") or "Vision Target").strip()[:40]
                v_reason = str(res.get("reason") or "").strip()[:100]
                v_ms = int(res.get("_latency_ms") or 0)
                self._trace(
                    "vision_recovery",
                    nudge=nudges,
                    latency_ms=v_ms,
                    action=v_act,
                    x=res.get("x"),
                    y=res.get("y"),
                    label=v_label,
                    reason=v_reason,
                    image=Path(str(res.get("_image") or "")).name,
                )
                if v_act == "pause":
                    self._log(f"[Vision {v_ms}ms] PAUSE: {v_reason}")
                    self.set_enabled(False, reason=f"Vision pause: {v_reason or v_label}")
                    return
                if v_act == "wait":
                    self._log(f"[Vision {v_ms}ms] WAIT: {v_reason}")
                    with self._lock:
                        self._last_action_ts = time.monotonic()
                    return
                if v_act == "scroll_down":
                    nx = float(res.get("x") or 0.50)
                    ny = float(res.get("y") or 0.65)
                    nx = min(0.90, max(0.10, nx))
                    ny = min(0.90, max(0.15, ny))
                    sx, sy = pane.to_screen(nx, ny)
                    self._log(f"[Vision {v_ms}ms] SCROLL DOWN at ({nx:.2f},{ny:.2f}): {v_reason}")
                    if not self._dry_run:
                        focus_window(hwnd)
                        scroll_screen(sx, sy, -4)
                    with self._lock:
                        self._last_action_ts = time.monotonic()
                    return
                if v_act == "click":
                    try:
                        nx = float(res.get("x"))
                        ny = float(res.get("y"))
                    except (TypeError, ValueError):
                        nx, ny = -1.0, -1.0
                    if 0.03 <= nx <= 0.97 and 0.05 <= ny <= 0.98:
                        self._log(f"[Vision {v_ms}ms] CLICK '{v_label}' ({nx:.2f},{ny:.2f}): {v_reason}")
                        self._click_norm(hwnd, pane, nx, ny, f"AGY Vision: {v_label}")
                        with self._lock:
                            self._last_action_ts = time.monotonic()
                        return
                self._log(f"[Vision {v_ms}ms] Unusable response ({v_act!r}); falling back to OpenCV nudge.")

        # If we're on the Pre-Race Paddock screen, ALWAYS click View Results (never green 'Race'!)
        if self._is_paddock_screen(bgr):
            self._trace("watchdog", nudge=nudges, mode="paddock_view_results")
            self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "View Results (Paddock)")
            return

        # Safe OpenCV green CTA filter: exclude Home's Rest button (x < 0.26) and Skip/Quick bar (y > 0.94)
        btns = [
            b for b in find_green_buttons(bgr, y_min=0.62, y_max=0.94)
            if b[0] >= 0.26
        ]
        self._trace(
            "watchdog",
            nudge=nudges,
            mode="opencv",
            green_btns=[(round(b[0], 2), round(b[1], 2)) for b in btns],
        )
        if btns:
            chosen = max(btns, key=lambda b: (b[1], b[0]))
            self._click_norm(hwnd, pane, chosen[0], chosen[1], f"Watchdog CTA #{nudges}")
        else:
            self._click_norm(hwnd, pane, NEUTRAL_TAP_POINT[0], NEUTRAL_TAP_POINT[1], f"Watchdog Tap #{nudges}")

    def _execute_advice(
        self,
        hwnd: int,
        pane: Rect,
        adv: Advice,
        gen: int,
        scen_id: int,
        turn: int,
    ) -> None:
        act = adv.action or {}
        kind = str(act.get("kind") or adv.category)
        home = self._home_map(scen_id, turn, is_summer=bool(act.get("is_summer")))

        # 0) Mid-race prediction & race-end screens (must be checked before category routing)
        if adv.raw_op == "race_prediction":
            if "ALARM CLOCK" in adv.headline.upper():
                self.set_enabled(False, reason=adv.headline)
                return
            # Advance past lineup/paddock and actively click bottom-right Skip Race ('>>|') until race_end arrives!
            for _ in range(14):
                if not self._still_valid(gen):
                    return
                bgr = grab_bgr(pane)
                if self._is_paddock_screen(bgr):
                    if not self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "View Results"):
                        return
                else:
                    btns = find_green_buttons(bgr, y_min=0.85, y_max=0.94) if bgr is not None else []
                    centered = [b for b in btns if 0.44 <= b[0] <= 0.56]
                    right_side = [b for b in btns if b[0] > 0.56]
                    if centered:
                        if not self._click_norm(hwnd, pane, centered[0][0], centered[0][1], "Race Lineup Start"):
                            return
                    elif right_side:
                        if not self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "View Results"):
                            return
                    else:
                        if not self._click_norm(hwnd, pane, RACE_SKIP_POINT[0], RACE_SKIP_POINT[1], "Skip Race (>>|)"):
                            return
                if not self._sleep_check(1.05, gen):
                    return
            return

        if adv.raw_op == "race_end":
            for _ in range(8):
                if not self._still_valid(gen):
                    return
                self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Race Next", y_min=0.78, y_max=0.94)
                if not self._sleep_check(0.95, gen):
                    return
            return

        # 1) Single-choice event / tap-through (also dismisses 2-choice Tutorial prompt & Paddock View Results!)
        if kind == "continue":
            for _ in range(8):
                if not self._still_valid(gen):
                    return
                bgr = grab_bgr(pane)
                if self._is_paddock_screen(bgr):
                    if not self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "View Results (Paddock)"):
                        return
                else:
                    tut_bars = detect_event_choice_centers(bgr, 2) if bgr is not None else []
                    if len(tut_bars) == 2:
                        if not self._click_norm(hwnd, pane, tut_bars[-1][0], tut_bars[-1][1], "Dismiss Tutorial Choice"):
                            return
                    else:
                        if not self._click_norm(hwnd, pane, NEUTRAL_TAP_POINT[0], NEUTRAL_TAP_POINT[1], "Continue Event"):
                            return
                if not self._sleep_check(0.85, gen):
                    return
            return

        # 2) Multi-choice event (wait up to ~4.2s for dialogue animation & choice bars to slide in)
        if kind == "event":
            slot = int(act.get("choice_slot") or adv.highlight_choice_slot or 1)
            count = int(act.get("choice_count") or 2)
            chosen_pt: tuple[float, float] | None = None
            bars_found = 0
            for _ in range(12):
                bgr = grab_bgr(pane)
                bars = detect_event_choice_centers(bgr, count) if bgr is not None else []
                if len(bars) >= slot:
                    chosen_pt = bars[slot - 1]
                    bars_found = len(bars)
                    break
                if not self._sleep_check(0.35, gen):
                    return
            if chosen_pt is None:
                ys = EVENT_CHOICE_FALLBACK_Y.get(count, EVENT_CHOICE_FALLBACK_Y[3])
                ny = ys[min(slot - 1, len(ys) - 1)]
                chosen_pt = (0.50, ny)
            self._trace("event_pick", slot=slot, count=count, bars_found=bars_found, pt=[round(chosen_pt[0], 3), round(chosen_pt[1], 3)])
            self._click_norm(hwnd, pane, chosen_pt[0], chosen_pt[1], f"Choice #{slot}")
            return

        # 3) Training (Speed / Stamina / Power / Guts / Wit)
        if kind == "training":
            fac = str(act.get("facility") or adv.highlight_facility or "")
            if fac not in TRAINING_FACILITY_POINTS:
                self._log(f"Unknown training facility: {fac!r}")
                return
            if not self._dismiss_blocking_modal_if_present(hwnd, pane, gen):
                return
            bgr_pre = grab_bgr(pane)
            on_home = self._is_home_rest_visible(bgr_pre) or bgr_pre is None
            if on_home:
                tx, ty = home["training"]
                if not self._click_norm(hwnd, pane, tx, ty, "Training Menu"):
                    return
                if not self._sleep_check(0.75, gen):
                    return
            fx, fy = TRAINING_FACILITY_POINTS[fac]
            if not self._click_norm(hwnd, pane, fx, fy, f"Select {fac.title()}"):
                return
            # Wait briefly — if Speed was already selected, 1st click may have executed it already!
            if not self._sleep_check(0.50, gen):
                return
            self._click_norm(hwnd, pane, fx, fy, f"Confirm {fac.title()}")
            return

        # 4) Rest / Infirmary
        if kind in ("rest", "infirmary"):
            if not self._dismiss_blocking_modal_if_present(hwnd, pane, gen):
                return
            bx, by = home[kind]
            if not self._click_norm(hwnd, pane, bx, by, kind.title()):
                return
            # Handle optional confirmation modal if game settings ask "Are you sure?"
            if self._sleep_check(0.75, gen):
                bgr = grab_bgr(pane)
                btns = find_green_buttons(bgr, y_min=0.58, y_max=0.76) if bgr is not None else []
                if btns:
                    right = max(btns, key=lambda b: b[0])
                    self._click_norm(hwnd, pane, right[0], right[1], f"{kind.title()} Confirm")
            return

        # 5) Recreation / Outing (Solo vs Pal/Group, including GM Choose Recreation Partner)
        if kind == "outing":
            if not self._dismiss_blocking_modal_if_present(hwnd, pane, gen):
                return
            bgr_pre = grab_bgr(pane)
            if self._is_home_rest_visible(bgr_pre) or bgr_pre is None:
                bx, by = home["recreation"]
                if not self._click_norm(hwnd, pane, bx, by, "Recreation"):
                    return
                if not self._sleep_check(0.75, gen):
                    return
            # If a Pal/Group outing modal opened (state didn't advance yet), pick the right card
            is_pal = bool(act.get("is_pal_outing"))
            select_id = int(act.get("select_id") or 0)
            if is_pal:
                if select_id in GM_OUTING_PARTNER_Y:
                    # Step 1: Select Progenitors & Guides on Choose Recreation modal (if still on that modal),
                    # or directly select the Goddess partner if already on Choose Recreation Partner!
                    partner_y = GM_OUTING_PARTNER_Y[select_id]
                    if not self._click_norm(hwnd, pane, 0.50, 0.34, "Pal/Group Recreation Row"):
                        return
                    if not self._sleep_check(0.65, gen):
                        return
                    self._click_norm(hwnd, pane, 0.50, partner_y, f"GM Partner ({select_id})")
                else:
                    pal_y = 0.48 if select_id <= 1 else 0.48
                    self._click_norm(hwnd, pane, 0.50, pal_y, "Pal Outing Card")
            else:
                self._click_norm(hwnd, pane, 0.50, 0.35, "Solo Outing Card")
            return

        # 6) Grand Masters Goddess Wisdom (3-step calibrated from live recordings:
        #    [Wisdom Acquired Confirm OR Home Tree] -> Insight Tree Absorb (0.715, 0.922) -> Confirm Absorb (0.715, 0.714))
        if kind == "wisdom":
            if "wisdom" not in home:
                self._log("Wisdom button not mapped for this scenario")
                return
            bgr0 = grab_bgr(pane)
            tree_btns = find_green_buttons(bgr0, y_min=0.86, y_max=0.96) if bgr0 is not None else []
            modal_btns = [b for b in (find_green_buttons(bgr0, y_min=0.59, y_max=0.70) if bgr0 is not None else []) if b[0] >= 0.55]
            if tree_btns:
                # Already on Insight Tree screen!
                pass
            elif modal_btns:
                # "Wisdom Acquired!" popup is on screen -> click green Confirm to open Insight Tree directly!
                chosen = max(modal_btns, key=lambda b: b[0])
                if not self._click_norm(hwnd, pane, chosen[0], chosen[1], "Wisdom Acquired Confirm"):
                    return
                if not self._sleep_check(0.75, gen):
                    return
            else:
                # On Home screen -> click Tree button (race days shift Tree to right at 0.82, 0.84)
                is_raceday = turn in (48, 72, 78) and "wisdom_raceday" in home
                wx, wy = home["wisdom_raceday"] if is_raceday else home["wisdom"]
                if not self._click_norm(hwnd, pane, wx, wy, "Goddess Wisdom / Tree"):
                    return
                if not self._sleep_check(0.75, gen):
                    return

            # Step 2: Click green "Absorb" button on Insight Tree screen
            if not self._click_green_or_fallback(hwnd, pane, WISDOM_ABSORB_TREE, "Insight Tree Absorb", y_min=0.85, y_max=0.97):
                return
            if not self._sleep_check(0.65, gen):
                return
            # Step 3: Click green "Absorb" button on Confirmation modal
            self._click_green_or_fallback(hwnd, pane, WISDOM_ABSORB_CONFIRM, "Confirm Absorb Wisdom", y_min=0.66, y_max=0.78)
            return

        # 7) Grand Live Concert
        if kind == "concert":
            if not self._dismiss_blocking_modal_if_present(hwnd, pane, gen):
                return
            cx, cy = home.get("concert", (0.50, 0.80))
            if not self._click_norm(hwnd, pane, cx, cy, "Start Concert"):
                return
            if self._sleep_check(0.75, gen):
                self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Concert Confirm")
            return

        # 8) Races (Mandatory, Voluntary, and Grand Masters Goddess Races)
        if kind in ("race", "venus_race"):
            if kind != "venus_race":
                if not self._dismiss_blocking_modal_if_present(hwnd, pane, gen):
                    return
            self._execute_race(hwnd, pane, act, gen, home)
            return

        # Anything else (e.g. Grand Live lesson slot selection) -> pause safely for user
        self.set_enabled(False, reason=f"Manual action needed: {adv.headline}")

    def _execute_race(
        self,
        hwnd: int,
        pane: Rect,
        act: dict[str, Any],
        gen: int,
        home: dict[str, tuple[float, float]],
    ) -> None:
        kind = str(act.get("kind") or "race")
        phase = str(act.get("phase") or "entry")
        mandatory = bool(act.get("mandatory", False)) or (kind == "venus_race")
        race_name = str(act.get("race_name") or "").strip()
        running_style = int(act.get("running_style") or 0)

        bgr0 = grab_bgr(pane)
        on_paddock = self._is_paddock_screen(bgr0)

        if not on_paddock and (phase == "entry" or self._is_home_rest_visible(bgr0) or kind == "venus_race" or not mandatory):
            if kind == "venus_race":
                # Growth Race / WBC / SWBC / Grand Masters: Skills is left (0.33, 0.85), GR/Race Day is right (0.66, 0.85)!
                if not self._click_norm(hwnd, pane, VENUS_RACE_BTN_POINT[0], VENUS_RACE_BTN_POINT[1], "GR / Goddess Race"):
                    return
                if not self._sleep_check(0.95, gen):
                    return
                bgr_after_gr = grab_bgr(pane)
                modal_btns = [
                    b for b in (find_green_buttons(bgr_after_gr, y_min=0.66, y_max=0.78) if bgr_after_gr is not None else [])
                    if b[0] >= 0.55
                ]
                if modal_btns:
                    chosen = max(modal_btns, key=lambda b: b[0])
                    if not self._click_norm(hwnd, pane, chosen[0], chosen[1], "GR Race Confirm"):
                        return
            elif mandatory:
                rx, ry = home["mandatory_race"]
                if not self._click_norm(hwnd, pane, rx, ry, "Mandatory Race"):
                    return
                if not self._sleep_check(0.90, gen):
                    return
                # Race Details modal green 'Race' button sits at ~(0.72, 0.72); fallback also covers bottom CTA
                self._click_green_or_fallback(hwnd, pane, RACE_DETAILS_CONFIRM, "Race Confirm", y_min=0.66, y_max=0.94)
            else:
                # Voluntary race: open Races list, find race_name via OCR (scrolling if needed)
                rx, ry = home["races"]
                if not self._click_norm(hwnd, pane, rx, ry, "Races Menu"):
                    return
                if not self._sleep_check(0.95, gen):
                    return
                found_pt: tuple[float, float] | None = None
                if race_name:
                    for scroll_try in range(5):
                        bgr = grab_bgr(pane)
                        found_pt = find_text_match_in_pane(bgr, race_name) if bgr is not None else None
                        if found_pt is not None:
                            break
                        if scroll_try < 4:
                            sx, sy = pane.to_screen(0.50, 0.65)
                            if not self._dry_run:
                                focus_window(hwnd)
                                scroll_screen(sx, sy, -4)
                            if not self._sleep_check(0.55, gen):
                                return
                if found_pt is None:
                    # Escalate to AGY Vision to locate the voluntary race card before pausing
                    bgr_v = grab_bgr(pane)
                    if bgr_v is not None and race_name:
                        self._log(f"OCR missed '{race_name}' — asking AGY Vision to locate race card...")
                        vres = self._ask_agy_vision_recovery(
                            bgr_v,
                            Advice(category="race", headline=f"ENTER RACE: {race_name}", action=act),
                            self._turn,
                            context_note=f"We are on the Races list looking for the race named '{race_name}'. Return click coordinates on that race card if visible, or pause if not found.",
                        )
                        if not self._still_valid(gen):
                            return
                        if isinstance(vres, dict) and str(vres.get("action") or "").lower() == "click":
                            try:
                                vx, vy = float(vres["x"]), float(vres["y"])
                                if 0.05 <= vx <= 0.95 and 0.10 <= vy <= 0.85:
                                    found_pt = (vx, vy)
                                    self._log(f"AGY Vision located '{race_name}' at ({vx:.2f},{vy:.2f})")
                            except (TypeError, ValueError, KeyError):
                                pass
                if found_pt is None:
                    self._log(f"Could not find voluntary race '{race_name}' via OCR/Vision — pausing for manual pick.")
                    self.set_enabled(False, reason=f"Pick race manually: {race_name}")
                    return
                if not self._click_norm(hwnd, pane, found_pt[0], found_pt[1], f"Race: {race_name}"):
                    return
                if not self._sleep_check(0.55, gen):
                    return
                if not self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Enter Race", y_min=0.78, y_max=0.94):
                    return
                if not self._sleep_check(0.65, gen):
                    return
                self._click_green_or_fallback(hwnd, pane, RACE_DETAILS_CONFIRM, "Race Modal OK", y_min=0.66, y_max=0.80)

        # Wait for paddock to appear before clicking View Results (never blindly click View Results on Home/Skills!)
        if not on_paddock:
            if not self._sleep_check(1.3, gen):
                return
            if not self._is_paddock_screen(grab_bgr(pane)):
                return

        # Click "View Results" (quick race skip) on Paddock screen
        self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "View Results")

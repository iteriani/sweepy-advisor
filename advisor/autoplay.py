from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2

from advisor.config import AdvisorConfig, PROJECT_ROOT
from advisor.formatter import Advice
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

# Fallback normalized Y positions for event choices (calibrated from 093_t07_ps5_click.jpg)
EVENT_CHOICE_FALLBACK_Y: dict[int, tuple[float, ...]] = {
    2: (0.555, 0.675),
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
STRATEGY_BTN_POINT: tuple[float, float] = (0.78, 0.72)
SEE_RESULTS_POINT: tuple[float, float] = (0.32, 0.92)
MODAL_CONFIRM_RIGHT: tuple[float, float] = (0.68, 0.67)
BOTTOM_CENTER_CTA: tuple[float, float] = (0.50, 0.89)

AUTO_PAUSE_CATEGORIES = frozenset({"finish", "skills", "evolve", "minigame", "error", "info"})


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
        self._state_gen: int = 0
        self._pending_advice: Advice | None = None
        self._pending_gen: int = 0
        self._last_acted_gen: int = -1

        self._worker = threading.Thread(target=self._run_loop, name="sweepy-autoplay", daemon=True)
        self._hotkey_thread = threading.Thread(target=self._hotkey_loop, name="sweepy-f8", daemon=True)
        self._worker.start()
        self._hotkey_thread.start()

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
                self._state_gen += 1
        elif etype == "advice":
            adv = ev.get("advice")
            if not isinstance(adv, Advice):
                return
            with self._lock:
                self._state_gen += 1
                self._pending_advice = adv
                self._pending_gen = self._state_gen
                self._wake_event.set()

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
                self.set_enabled(False, reason="Overlay covers click target")
                return False
        if self._dry_run:
            self._log(f"[DRY-RUN] Would click {label} at ({sx}, {sy}) [norm {nx:.2f},{ny:.2f}]")
            return True
        focus_window(hwnd)
        cx, cy = click_screen(sx, sy)
        self._log(f"Clicked {label} ({cx}, {cy})")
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
                if adv is None or gen == self._last_acted_gen:
                    continue
                if adv.category == "searching":
                    continue
                self._last_acted_gen = gen
                scen_id = self._scenario_id
                turn = self._turn

            if adv.category in AUTO_PAUSE_CATEGORIES:
                self.set_enabled(False, reason=f"Manual step: {adv.headline}")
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
                self._execute_advice(hwnd, pane, adv, gen, scen_id, turn)
            except Exception as exc:
                self._log(f"Error executing {adv.headline}: {exc}")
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

        if adv.raw_op == "race_end":
            for _ in range(6):
                if not self._still_valid(gen):
                    return
                self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Race Next", y_min=0.78, y_max=0.98)
                if not self._sleep_check(1.0, gen):
                    return
            return

        # 1) Single-choice event / tap-through
        if kind == "continue":
            for _ in range(8):
                if not self._still_valid(gen):
                    return
                if not self._click_norm(hwnd, pane, NEUTRAL_TAP_POINT[0], NEUTRAL_TAP_POINT[1], "Continue Event"):
                    return
                if not self._sleep_check(0.85, gen):
                    return
            return

        # 2) Multi-choice event
        if kind == "event":
            slot = int(act.get("choice_slot") or adv.highlight_choice_slot or 1)
            count = int(act.get("choice_count") or 2)
            # Wait briefly for choice bars to finish sliding in
            chosen_pt: tuple[float, float] | None = None
            for _ in range(4):
                bgr = grab_bgr(pane)
                bars = detect_event_choice_centers(bgr, count) if bgr is not None else []
                if len(bars) >= slot:
                    chosen_pt = bars[slot - 1]
                    break
                if not self._sleep_check(0.35, gen):
                    return
            if chosen_pt is None:
                ys = EVENT_CHOICE_FALLBACK_Y.get(count, EVENT_CHOICE_FALLBACK_Y[3])
                ny = ys[min(slot - 1, len(ys) - 1)]
                chosen_pt = (0.50, ny)
            self._click_norm(hwnd, pane, chosen_pt[0], chosen_pt[1], f"Choice #{slot}")
            return

        # 3) Training (Speed / Stamina / Power / Guts / Wit)
        if kind == "training":
            fac = str(act.get("facility") or adv.highlight_facility or "")
            if fac not in TRAINING_FACILITY_POINTS:
                self._log(f"Unknown training facility: {fac!r}")
                return
            tx, ty = home["training"]
            if not self._click_norm(hwnd, pane, tx, ty, "Training Menu"):
                return
            if not self._sleep_check(0.55, gen):
                return
            fx, fy = TRAINING_FACILITY_POINTS[fac]
            if not self._click_norm(hwnd, pane, fx, fy, f"Select {fac.title()}"):
                return
            # Wait briefly — if Speed was already selected, 1st click may have executed it already!
            if not self._sleep_check(0.45, gen):
                return
            self._click_norm(hwnd, pane, fx, fy, f"Confirm {fac.title()}")
            return

        # 4) Rest / Infirmary
        if kind in ("rest", "infirmary"):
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

        # 5) Recreation / Outing (Solo vs Pal/Group)
        if kind == "outing":
            bx, by = home["recreation"]
            if not self._click_norm(hwnd, pane, bx, by, "Recreation"):
                return
            if not self._sleep_check(0.65, gen):
                return
            # If a Pal/Group outing modal opened (state didn't advance yet), pick the right card
            is_pal = bool(act.get("is_pal_outing"))
            select_id = int(act.get("select_id") or 0)
            if is_pal:
                # Pal/Group card is usually below the solo trainee outing card (2nd row ~0.47, 3rd ~0.58)
                pal_y = 0.47 if select_id <= 1 else min(0.68, 0.36 + 0.11 * select_id)
                self._click_norm(hwnd, pane, 0.50, pal_y, "Pal Outing Card")
            else:
                self._click_norm(hwnd, pane, 0.50, 0.35, "Solo Outing Card")
            return

        # 6) Grand Masters Goddess Wisdom (Insight Tree -> green Absorb button at ~0.72, 0.92)
        if kind == "wisdom":
            if "wisdom" not in home:
                self._log("Wisdom button not mapped for this scenario")
                return
            # On Race Days (e.g., Turn 48/72/78), the Tree button is on the right at (0.82, 0.84)
            is_raceday = turn in (48, 72, 78) and "wisdom_raceday" in home
            wx, wy = home["wisdom_raceday"] if is_raceday else home["wisdom"]
            if not self._click_norm(hwnd, pane, wx, wy, "Goddess Wisdom / Tree"):
                return
            if not self._sleep_check(0.75, gen):
                return
            self._click_green_or_fallback(hwnd, pane, (0.72, 0.92), "Absorb Wisdom", y_min=0.84, y_max=0.97)
            return

        # 7) Grand Live Concert
        if kind == "concert":
            cx, cy = home.get("concert", (0.50, 0.80))
            if not self._click_norm(hwnd, pane, cx, cy, "Start Concert"):
                return
            if self._sleep_check(0.75, gen):
                self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Concert Confirm")
            return

        # 8) Races (Mandatory, Voluntary, and Grand Masters Goddess Races)
        if kind in ("race", "venus_race"):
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

        if phase == "entry":
            if mandatory:
                rx, ry = home["mandatory_race"]
                if not self._click_norm(hwnd, pane, rx, ry, "Mandatory Race"):
                    return
                if not self._sleep_check(0.85, gen):
                    return
                self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Race Confirm", y_min=0.75, y_max=0.96)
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
                    self._log(f"Could not find voluntary race '{race_name}' via OCR — pausing for manual pick.")
                    self.set_enabled(False, reason=f"Pick race manually: {race_name}")
                    return
                if not self._click_norm(hwnd, pane, found_pt[0], found_pt[1], f"Race: {race_name}"):
                    return
                if not self._sleep_check(0.55, gen):
                    return
                if not self._click_green_or_fallback(hwnd, pane, BOTTOM_CENTER_CTA, "Enter Race", y_min=0.78, y_max=0.98):
                    return
                if not self._sleep_check(0.65, gen):
                    return
                self._click_green_or_fallback(hwnd, pane, MODAL_CONFIRM_RIGHT, "Race Modal OK", y_min=0.58, y_max=0.80)

        # Wait for paddock / race_entry to settle before setting style & clicking See Results
        if not self._sleep_check(1.3, gen):
            return

        if 1 <= running_style <= 4:
            if not self._click_norm(hwnd, pane, STRATEGY_BTN_POINT[0], STRATEGY_BTN_POINT[1], "Change Strategy"):
                return
            if not self._sleep_check(0.55, gen):
                return
            sx, sy = RUNNING_STYLE_POINTS[running_style]
            if not self._click_norm(hwnd, pane, sx, sy, f"Style {running_style}"):
                return
            if not self._sleep_check(0.4, gen):
                return
            self._click_green_or_fallback(hwnd, pane, MODAL_CONFIRM_RIGHT, "Confirm Strategy", y_min=0.60, y_max=0.82)
            if not self._sleep_check(0.55, gen):
                return

        # Click "See Results" (quick race skip) on paddock screen
        self._click_norm(hwnd, pane, SEE_RESULTS_POINT[0], SEE_RESULTS_POINT[1], "See Results")

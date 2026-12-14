from __future__ import annotations

import ctypes
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from advisor.config import AdvisorConfig, PROJECT_ROOT
from advisor.formatter import Advice
from advisor.win_input import (
    Rect,
    compute_play_pane,
    find_game_window,
    get_cursor_pos,
    grab_bgr,
)

_user32 = ctypes.windll.user32
_VK_LBUTTON = 0x01


def _frame_signature(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, (48, 85), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


class ScreenRecorder:
    """
    Passive, zero-effort recorder that silently saves deduplicated play-pane JPEGs
    and logs the exact normalized (nx, ny) coordinates of your manual clicks inside
    the game window alongside Frida state & Sweepy advice.

    Just play normally — then inspect `snapshots/<session>/clicks.jsonl` + frames
    to calibrate every sub-screen (Training, Outings, Events, Goddess, Races) to
    100% pixel accuracy.
    """

    def __init__(
        self,
        config: AdvisorConfig,
        *,
        on_log: Callable[[str], None] | None = None,
        get_overlay_rect: Callable[[], Rect | None] | None = None,
        max_frames: int = 180,
    ) -> None:
        self.config = config
        self.on_log = on_log
        self.get_overlay_rect = get_overlay_rect
        self.max_frames = int(max_frames)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._enabled = bool(config.data.get("record_screens", True))

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session_dir: Path = PROJECT_ROOT / "snapshots" / f"run_{stamp}"
        self._log_path: Path = self.session_dir / "events.jsonl"
        self._frame_count = 0
        self._last_sig: np.ndarray | None = None
        self._last_capture_ts = 0.0

        self._turn = 0
        self._scenario_id = 5
        self._playing_state = 0
        self._last_advice_headline = ""
        self._last_advice_cat = ""
        self._last_advice_op = ""

        self._thread = threading.Thread(target=self._watch_clicks, name="sweepy-recorder", daemon=True)
        self._thread.start()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        self.config.update(record_screens=self._enabled)

    def stop(self) -> None:
        self._stop_event.set()

    def on_engine_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "telemetry":
            t = ev.get("data") or {}
            with self._lock:
                self._turn = int(t.get("turn") or self._turn)
                self._scenario_id = int(t.get("scenario_id") or self._scenario_id)
                self._playing_state = int(t.get("playing_state") or self._playing_state)
        elif etype == "advice":
            adv = ev.get("advice")
            if not isinstance(adv, Advice) or adv.category == "searching":
                return
            with self._lock:
                self._last_advice_headline = adv.headline
                self._last_advice_cat = adv.category
                self._last_advice_op = adv.raw_op
                enabled = self._enabled
            if enabled:
                threading.Thread(
                    target=self._capture_delayed,
                    args=(0.45, f"advice_{adv.category}", None),
                    daemon=True,
                ).start()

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

    def _watch_clicks(self) -> None:
        was_down = False
        while not self._stop_event.is_set():
            try:
                if not self.enabled:
                    was_down = False
                    self._stop_event.wait(timeout=0.25)
                    continue
                is_down = bool(_user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
                if is_down and not was_down:
                    sx, sy = get_cursor_pos()
                    # Ignore clicks inside the Sweepy overlay
                    ov_rect = self.get_overlay_rect() if callable(self.get_overlay_rect) else None
                    if ov_rect is None or not ov_rect.contains(sx, sy):
                        found = find_game_window(self.config.data["process_name"])
                        if found is not None:
                            _hwnd, crect = found
                            pane = self._resolve_pane(crect)
                            if pane.contains(sx, sy):
                                nx = round((sx - pane.x) / max(1, pane.w), 4)
                                ny = round((sy - pane.y) / max(1, pane.h), 4)
                                # Capture the screen BEFORE the click's transition (right now!)
                                # with a red dot marking where the user clicked
                                self._capture_now(
                                    tag="click",
                                    click_norm=(nx, ny),
                                    pane=pane,
                                    force_save=True,
                                )
                                # Also capture the resulting screen shortly after
                                threading.Thread(
                                    target=self._capture_delayed,
                                    args=(0.55, "after_click", None),
                                    daemon=True,
                                ).start()
                was_down = is_down
            except Exception:
                pass
            self._stop_event.wait(timeout=0.03)

    def _capture_delayed(
        self,
        delay_s: float,
        tag: str,
        click_norm: tuple[float, float] | None,
    ) -> None:
        if self._stop_event.wait(timeout=delay_s):
            return
        if not self.enabled:
            return
        found = find_game_window(self.config.data["process_name"])
        if found is None:
            return
        _hwnd, crect = found
        pane = self._resolve_pane(crect)
        self._capture_now(tag=tag, click_norm=click_norm, pane=pane, force_save=False)

    def _capture_now(
        self,
        *,
        tag: str,
        click_norm: tuple[float, float] | None,
        pane: Rect,
        force_save: bool,
    ) -> None:
        with self._lock:
            if not self._enabled or self._frame_count >= self.max_frames:
                return
            now = time.monotonic()
            if not force_save and (now - self._last_capture_ts) < 0.35:
                return

        bgr = grab_bgr(pane)
        if bgr is None or bgr.size == 0:
            return
        sig = _frame_signature(bgr)

        with self._lock:
            if self._frame_count >= self.max_frames:
                return
            if not force_save and self._last_sig is not None:
                diff = float(np.mean(np.abs(sig - self._last_sig)))
                if diff < 7.5:
                    return
            self._last_sig = sig
            self._last_capture_ts = time.monotonic()
            self._frame_count += 1
            idx = self._frame_count
            turn = self._turn
            ps = self._playing_state
            scen = self._scenario_id
            headline = self._last_advice_headline
            cat = self._last_advice_cat
            raw_op = self._last_advice_op

        self.session_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{idx:03d}_t{turn:02d}_ps{ps}_{tag}.jpg"
        fpath = self.session_dir / fname

        out_bgr = bgr
        if click_norm is not None:
            out_bgr = bgr.copy()
            h, w = out_bgr.shape[:2]
            cx, cy = int(round(click_norm[0] * w)), int(round(click_norm[1] * h))
            cv2.circle(out_bgr, (cx, cy), 12, (0, 0, 255), 3)
            cv2.circle(out_bgr, (cx, cy), 3, (0, 255, 255), -1)
            cv2.putText(
                out_bgr,
                f"({click_norm[0]:.3f},{click_norm[1]:.3f})",
                (max(4, min(w - 150, cx - 50)), max(22, cy - 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imwrite(str(fpath), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])

        record = {
            "idx": idx,
            "ts": round(time.time(), 3),
            "file": fname,
            "tag": tag,
            "turn": turn,
            "scenario_id": scen,
            "playing_state": ps,
            "advice_category": cat,
            "advice_headline": headline,
            "advice_op": raw_op,
            "click_norm": list(click_norm) if click_norm is not None else None,
            "pane": [pane.x, pane.y, pane.w, pane.h],
        }
        try:
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

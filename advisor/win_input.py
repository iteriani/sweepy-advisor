from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import random
import time
from dataclasses import dataclass
from typing import Any

import cv2
import mss
import numpy as np

# Enable DPI awareness so GetClientRect / ClientToScreen match physical pixels used by mss & SendInput
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32

_TH32CS_SNAPPROCESS = 0x00000002
_VK_F8 = 0x77
_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_ABSOLUTE = 0x8000
_MOUSEEVENTF_VIRTUALDESK = 0x4000


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG),
        ("dwFlags", wt.DWORD),
        ("szExeFile", wt.WCHAR * 260),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wt.DWORD),
        ("union", _INPUT_UNION),
    ]


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        return int(round(self.x + nx * self.w)), int(round(self.y + ny * self.h))

    def contains(self, sx: int, sy: int) -> bool:
        return self.x <= sx < (self.x + self.w) and self.y <= sy < (self.y + self.h)


def find_pids_by_name(process_name: str) -> set[int]:
    target = str(process_name or "").strip().lower()
    if not target:
        return set()
    snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snap in (0, -1, wt.HANDLE(-1).value):
        return set()
    pids: set[int] = set()
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == target:
                pids.add(int(entry.th32ProcessID))
            ok = _kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snap)
    return pids


def find_game_window(process_name: str = "UmamusumePrettyDerby.exe") -> tuple[int, Rect] | None:
    """Locate the main visible client rectangle of UmamusumePrettyDerby.exe by PID."""
    pids = find_pids_by_name(process_name)
    if not pids:
        return None

    best: tuple[int, Rect] | None = None
    best_area = 0

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def _enum_cb(hwnd: int, _lp: int) -> bool:
        nonlocal best, best_area
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True
        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) not in pids:
            return True
        crect = wt.RECT()
        if not _user32.GetClientRect(hwnd, ctypes.byref(crect)):
            return True
        cw, ch = int(crect.right - crect.left), int(crect.bottom - crect.top)
        if cw < 240 or ch < 240:
            return True
        pt = wt.POINT(0, 0)
        _user32.ClientToScreen(hwnd, ctypes.byref(pt))
        area = cw * ch
        if area > best_area:
            best_area = area
            best = (int(hwnd), Rect(int(pt.x), int(pt.y), cw, ch))
        return True

    _user32.EnumWindows(_enum_cb, 0)
    return best


def compute_play_pane(client_rect: Rect) -> Rect:
    """
    Compute the 9:16 Career play pane inside the game client area.
    - In portrait mode (w <= h * 0.72), the whole client area is the play pane.
    - In Steam PC landscape mode (e.g., 16:9), Umamusume renders the 9:16 Career viewport
      centered inside the left half of the window (with the Log/Info panel on the right half).
    """
    w, h = client_rect.w, client_rect.h
    if w <= int(h * 0.72):
        return client_rect

    # Landscape Steam PC layout: 9:16 career pane sits inside the left half of the client window
    pane_w = int(round(h * (9.0 / 16.0)))
    left_half_w = w // 2
    if pane_w <= left_half_w:
        # Slight horizontal centering within the left half (verified against live Steam layout)
        offset_x = (left_half_w - pane_w) // 2
        return Rect(client_rect.x + offset_x, client_rect.y, pane_w, h)
    return Rect(client_rect.x, client_rect.y, left_half_w, h)


def get_cursor_pos() -> tuple[int, int]:
    pt = wt.POINT()
    _user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_failsafe_corner(threshold: int = 6) -> bool:
    x, y = get_cursor_pos()
    return x <= threshold and y <= threshold


def poll_f8_pressed() -> bool:
    """Returns True once per F8 key press (LSB of GetAsyncKeyState)."""
    return bool(_user32.GetAsyncKeyState(_VK_F8) & 0x0001)


def focus_window(hwnd: int) -> bool:
    try:
        if _user32.GetForegroundWindow() == hwnd:
            return True
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        _user32.SetForegroundWindow(hwnd)
        time.sleep(0.08)
        return True
    except Exception:
        return False


def grab_bgr(rect: Rect) -> np.ndarray | None:
    if rect.w <= 0 or rect.h <= 0:
        return None
    with mss.mss() as sct:
        shot = sct.grab({"left": rect.x, "top": rect.y, "width": rect.w, "height": rect.h})
        arr = np.asarray(shot, dtype=np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)


def _send_mouse(dx: int, dy: int, flags: int, mouse_data: int = 0) -> None:
    inp = _INPUT(type=_INPUT_MOUSE)
    inp.union.mi = _MOUSEINPUT(dx=dx, dy=dy, mouseData=mouse_data, dwFlags=flags, time=0, dwExtraInfo=0)
    _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def _screen_to_abs(sx: int, sy: int) -> tuple[int, int]:
    vx = _user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
    vy = _user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
    vw = max(1, _user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
    vh = max(1, _user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
    ax = int(round((sx - vx) * 65535.0 / max(1, vw - 1)))
    ay = int(round((sy - vy) * 65535.0 / max(1, vh - 1)))
    return max(0, min(65535, ax)), max(0, min(65535, ay))


def click_screen(sx: int, sy: int, *, jitter_px: int = 3, dwell_s: float = 0.045) -> tuple[int, int]:
    """Move cursor and perform a left click via Win32 SendInput."""
    jx = sx + random.randint(-jitter_px, jitter_px) if jitter_px > 0 else sx
    jy = sy + random.randint(-jitter_px, jitter_px) if jitter_px > 0 else sy
    ax, ay = _screen_to_abs(jx, jy)
    move_flags = _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK
    _send_mouse(ax, ay, move_flags)
    time.sleep(0.025)
    _send_mouse(ax, ay, move_flags | _MOUSEEVENTF_LEFTDOWN)
    time.sleep(max(0.02, dwell_s + random.uniform(-0.01, 0.015)))
    _send_mouse(ax, ay, move_flags | _MOUSEEVENTF_LEFTUP)
    return jx, jy


def scroll_screen(sx: int, sy: int, clicks: int) -> None:
    """Scroll vertically at (sx, sy); negative clicks scroll down."""
    ax, ay = _screen_to_abs(sx, sy)
    move_flags = _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK
    _send_mouse(ax, ay, move_flags)
    time.sleep(0.03)
    delta = int(clicks) * 120
    _send_mouse(0, 0, _MOUSEEVENTF_WHEEL, mouse_data=delta & 0xFFFFFFFF)

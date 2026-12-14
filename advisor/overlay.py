from __future__ import annotations

import queue
import tkinter as tk
from typing import Any

from advisor.autoplay import AutoPlayer
from advisor.config import (
    AdvisorConfig,
    PARENT_FILTER_FULL_MASKS,
    PARENT_FILTER_ROW_WIDTHS,
    normalize_parent_config,
)
from advisor.formatter import Advice
from advisor.recorder import ScreenRecorder
from advisor.state_engine import AdvisorEngine
from advisor.win_input import Rect

MOOD_LABELS: dict[int, tuple[str, str]] = {
    1: ("Awful", "#ff7675"),
    2: ("Bad", "#fab1a0"),
    3: ("Normal", "#ffeaa7"),
    4: ("Good", "#81ecec"),
    5: ("Great", "#55efc4"),
}


def format_summer_countdown(turn: int) -> str:
    if turn <= 0:
        return "?"
    if turn < 37:
        return f"{37 - turn}t"
    if 37 <= turn <= 40:
        return "ACTIVE!"
    if turn < 61:
        return f"{61 - turn}t"
    if 61 <= turn <= 64:
        return "ACTIVE!"
    return "Done"


class AdvisorOverlay(tk.Tk):
    """Dark, frameless, always-on-top overlay inspired by SweepTosher/dumper + live Sweepy advice."""

    def __init__(
        self,
        config: AdvisorConfig,
        engine: AdvisorEngine,
        autoplayer: AutoPlayer | None = None,
        recorder: ScreenRecorder | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.engine = engine
        self.autoplayer = autoplayer
        self.recorder = recorder
        self.ui_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        self.overrideredirect(True)
        self.geometry("920x590")
        self.configure(bg="#0b0d10")

        # Keep taskbar presence on Windows even with overrideredirect(True)
        try:
            import ctypes
            hwnd = self.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            if parent:
                style = ctypes.windll.user32.GetWindowLongW(parent, -20)
                style = (style & ~0x00000080) | 0x00040000
                ctypes.windll.user32.SetWindowLongW(parent, -20, style)
                ctypes.windll.user32.SetWindowPos(parent, 0, 0, 0, 0, 0, 0x0027)
        except Exception:
            pass

        self.aot = bool(config.data.get("always_on_top", True))
        self.opacity = float(config.data.get("opacity", 0.96))
        self.attributes("-topmost", self.aot)
        self.attributes("-alpha", self.opacity)

        self._drag_x = 0
        self._drag_y = 0
        self._current_event: dict[str, Any] | None = None
        self._highlight_choice: int | None = None
        self._highlight_facility: str | None = None
        self._settings_visible = False
        self._parent_dialog: tk.Toplevel | None = None

        self._build_title_bar()
        self._build_hero_banner()
        self._build_telemetry_bar()
        self._build_facilities_strip()
        self._build_event_panel()
        self._build_controls_and_log()

        if not config.data.get("api_key"):
            self._toggle_settings(force=True)

        self.after(80, self._poll_queue)

    # ------------------------------------------------------------------
    # Thread-safe enqueue from engine / Frida
    # ------------------------------------------------------------------
    def push_event(self, payload: dict[str, Any]) -> None:
        self.ui_queue.put(payload)

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_title_bar(self) -> None:
        self.title_bar = tk.Frame(self, bg="#161b22", height=30)
        self.title_bar.pack(fill="x", side="top")
        self.title_bar.pack_propagate(False)

        self.title_lbl = tk.Label(
            self.title_bar,
            text=" SWEEPY ADVISOR ",
            fg="#e6edf3",
            bg="#161b22",
            font=("Consolas", 10, "bold"),
        )
        self.title_lbl.pack(side="left", padx=(6, 8))

        self.frida_badge = tk.Label(
            self.title_bar,
            text="● FRIDA: WAITING",
            fg="#f39c12",
            bg="#161b22",
            font=("Consolas", 8, "bold"),
        )
        self.frida_badge.pack(side="left", padx=6)

        self.brain_badge = tk.Label(
            self.title_bar,
            text="● BRAIN: CHECKING",
            fg="#74b9ff",
            bg="#161b22",
            font=("Consolas", 8, "bold"),
        )
        self.brain_badge.pack(side="left", padx=6)

        btn_close = tk.Button(
            self.title_bar,
            text="✕",
            command=self._on_close,
            bg="#161b22",
            fg="#8b949e",
            activebackground="#da3633",
            activeforeground="white",
            bd=0,
            font=("Consolas", 10),
            width=3,
        )
        btn_close.pack(side="right")

        btn_min = tk.Button(
            self.title_bar,
            text="—",
            command=self.iconify,
            bg="#161b22",
            fg="#8b949e",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 10),
            width=3,
        )
        btn_min.pack(side="right")

        self.btn_aot = tk.Button(
            self.title_bar,
            text="PIN: ON" if self.aot else "PIN: OFF",
            command=self._toggle_aot,
            bg="#21262d",
            fg="#e6edf3",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8),
            padx=6,
        )
        self.btn_aot.pack(side="right", padx=3, pady=3)

        self.btn_alpha = tk.Button(
            self.title_bar,
            text=f"{int(self.opacity * 100)}%",
            command=self._cycle_opacity,
            bg="#21262d",
            fg="#e6edf3",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8),
            padx=6,
        )
        self.btn_alpha.pack(side="right", padx=3, pady=3)

        self.btn_settings = tk.Button(
            self.title_bar,
            text="⚙ KEY",
            command=self._toggle_settings,
            bg="#21262d",
            fg="#e6edf3",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8),
            padx=6,
        )
        self.btn_settings.pack(side="right", padx=3, pady=3)

        for widget in (self.title_bar, self.title_lbl, self.frida_badge, self.brain_badge):
            widget.bind("<Button-1>", self._start_move)
            widget.bind("<B1-Motion>", self._do_move)

    def _build_hero_banner(self) -> None:
        self.hero_outer = tk.Frame(
            self,
            bg="#12171e",
            highlightbackground="#30363d",
            highlightthickness=2,
        )
        self.hero_outer.pack(fill="x", padx=10, pady=(8, 6))

        self.hero_accent = tk.Frame(self.hero_outer, bg="#636e72", width=8)
        self.hero_accent.pack(side="left", fill="y")

        hero_body = tk.Frame(self.hero_outer, bg="#12171e")
        hero_body.pack(side="left", fill="both", expand=True, padx=12, pady=8)

        self.hero_headline = tk.Label(
            hero_body,
            text="WAITING FOR CAREER DATA...",
            fg="#ffffff",
            bg="#12171e",
            font=("Consolas", 17, "bold"),
            anchor="w",
            justify="left",
            wraplength=830,
        )
        self.hero_headline.pack(fill="x", anchor="w")

        self.hero_subline = tk.Label(
            hero_body,
            text="Start/resume a career, or if already in-career, tap an action (or Menu -> Title -> Resume)",
            fg="#b1bac4",
            bg="#12171e",
            font=("Consolas", 10),
            anchor="w",
            justify="left",
            wraplength=830,
        )
        self.hero_subline.pack(fill="x", anchor="w", pady=(3, 0))

    def _build_telemetry_bar(self) -> None:
        bar = tk.Frame(self, bg="#0b0d10")
        bar.pack(fill="x", padx=10, pady=(0, 4))

        self.chara_lbl = tk.Label(
            bar,
            text="Trainee: —",
            fg="#e6edf3",
            bg="#0b0d10",
            font=("Consolas", 9, "bold"),
        )
        self.chara_lbl.pack(side="left")

        self.scenario_lbl = tk.Label(
            bar,
            text="",
            fg="#74b9ff",
            bg="#0b0d10",
            font=("Consolas", 9, "bold"),
        )
        self.scenario_lbl.pack(side="left", padx=(10, 0))

        self.extra_scenario_lbl = tk.Label(
            bar,
            text="",
            fg="#ffeaa7",
            bg="#0b0d10",
            font=("Consolas", 9),
        )
        self.extra_scenario_lbl.pack(side="right")

        bar2 = tk.Frame(self, bg="#0b0d10")
        bar2.pack(fill="x", padx=10, pady=(0, 6))

        self.energy_lbl = tk.Label(
            bar2,
            text="Energy: ?/?",
            fg="#55efc4",
            bg="#0b0d10",
            font=("Consolas", 10, "bold"),
        )
        self.energy_lbl.pack(side="left")

        self.turn_lbl = tk.Label(
            bar2,
            text="  |  Turn: ?  |  Summer: ?  |  Mood: ?  |  SP: 0",
            fg="#c9d1d9",
            bg="#0b0d10",
            font=("Consolas", 9),
        )
        self.turn_lbl.pack(side="left")

    def _build_facilities_strip(self) -> None:
        self.fac_frame = tk.Frame(self, bg="#0b0d10")
        self.fac_frame.pack(fill="x", padx=10, pady=(0, 6))
        for i in range(5):
            self.fac_frame.columnconfigure(i, weight=1)

        stats_info = [
            ("Speed", "speed", "#ff7675"),
            ("Stamina", "stamina", "#74b9ff"),
            ("Power", "power", "#ffeaa7"),
            ("Guts", "guts", "#a29bfe"),
            ("Wit", "wiz", "#55efc4"),
        ]

        self.fac_widgets: dict[str, dict[str, Any]] = {}
        for idx, (display_name, key, color) in enumerate(stats_info):
            card = tk.Frame(
                self.fac_frame,
                bg="#12171e",
                highlightbackground="#262c36",
                highlightthickness=1,
            )
            card.grid(row=0, column=idx, padx=4, pady=2, sticky="nsew")

            hdr = tk.Label(
                card,
                text=f"{display_name}: —",
                fg=color,
                bg="#12171e",
                font=("Consolas", 9, "bold"),
            )
            hdr.pack(anchor="w", padx=6, pady=(4, 0))

            cap = tk.Label(
                card,
                text="? to cap",
                fg="#8b949e",
                bg="#12171e",
                font=("Consolas", 8),
            )
            cap.pack(anchor="w", padx=6)

            gains = tk.Label(
                card,
                text="Stat +0 · SP +0",
                fg="#e6edf3",
                bg="#12171e",
                font=("Consolas", 8),
            )
            gains.pack(anchor="w", padx=6)

            energy = tk.Label(
                card,
                text="Energy +0 · Fail 0%",
                fg="#b1bac4",
                bg="#12171e",
                font=("Consolas", 8),
            )
            energy.pack(anchor="w", padx=6, pady=(0, 4))

            self.fac_widgets[key] = {
                "card": card,
                "hdr": hdr,
                "cap": cap,
                "gains": gains,
                "energy": energy,
                "display_name": display_name,
                "color": color,
            }

    def _build_event_panel(self) -> None:
        self.event_header = tk.Label(
            self,
            text="Event: None active",
            fg="#c9d1d9",
            bg="#0b0d10",
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.event_header.pack(fill="x", padx=12, pady=(2, 2))

        self.choices_frame = tk.Frame(self, bg="#0b0d10")
        self.choices_frame.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.choices_frame.grid_rowconfigure(0, weight=1)

        self.choice_cards: list[dict[str, Any]] = []
        for i in range(6):
            card = tk.Frame(
                self.choices_frame,
                bg="#12171e",
                highlightbackground="#262c36",
                highlightthickness=1,
            )
            hdr = tk.Label(
                card,
                text=f"Choice {i + 1}",
                fg="#ffffff",
                bg="#1f2630",
                font=("Consolas", 9, "bold"),
                anchor="center",
                pady=2,
            )
            hdr.pack(fill="x", side="top")

            energy = tk.Label(card, text="", fg="#55efc4", bg="#12171e", font=("Consolas", 8), justify="left", anchor="w", wraplength=190)
            energy.pack(fill="x", padx=6, pady=1)

            stats = tk.Label(card, text="", fg="#ffeaa7", bg="#12171e", font=("Consolas", 8), justify="left", anchor="w", wraplength=190)
            stats.pack(fill="x", padx=6, pady=1)

            hints = tk.Label(card, text="", fg="#ff7675", bg="#12171e", font=("Consolas", 8), justify="left", anchor="w", wraplength=190)
            hints.pack(fill="x", padx=6, pady=1)

            conds = tk.Label(card, text="", fg="#c9d1d9", bg="#12171e", font=("Consolas", 8), justify="left", anchor="w", wraplength=190)
            conds.pack(fill="x", padx=6, pady=(1, 4))

            self.choice_cards.append({
                "frame": card,
                "header": hdr,
                "energy": energy,
                "stats": stats,
                "hints": hints,
                "conds": conds,
            })

    def _build_controls_and_log(self) -> None:
        # Collapsible settings bar for API Key & URL
        self.settings_frame = tk.Frame(self, bg="#161b22", highlightbackground="#30363d", highlightthickness=1)

        tk.Label(self.settings_frame, text="API Key:", fg="#c9d1d9", bg="#161b22", font=("Consolas", 8)).pack(side="left", padx=(8, 4), pady=5)
        self.key_var = tk.StringVar(value=str(self.config.data.get("api_key") or ""))
        self.key_entry = tk.Entry(
            self.settings_frame,
            textvariable=self.key_var,
            bg="#0b0d10",
            fg="#e6edf3",
            insertbackground="#e6edf3",
            font=("Consolas", 8),
            width=42,
            show="*",
            relief="flat",
        )
        self.key_entry.pack(side="left", padx=4, pady=5)

        tk.Button(
            self.settings_frame,
            text="Save Key",
            command=self._save_key,
            bg="#238636",
            fg="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        ).pack(side="left", padx=4)

        tk.Button(
            self.settings_frame,
            text="Get Free Key",
            command=self.engine.request_free_key_async,
            bg="#1f6feb",
            fg="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        ).pack(side="left", padx=4)

        # Action toolbar
        toolbar = tk.Frame(self, bg="#0b0d10")
        toolbar.pack(fill="x", padx=10, pady=(0, 4))

        self.auto_var = tk.BooleanVar(value=bool(self.config.data.get("auto_ask", True)))
        tk.Checkbutton(
            toolbar,
            text="Auto-Ask",
            variable=self.auto_var,
            command=lambda: self.engine.update_config(auto_ask=self.auto_var.get()),
            bg="#0b0d10",
            fg="#c9d1d9",
            selectcolor="#161b22",
            activebackground="#0b0d10",
            activeforeground="white",
            font=("Consolas", 8),
        ).pack(side="left", padx=(0, 8))

        self.clocks_var = tk.BooleanVar(value=bool(self.config.data.get("burn_clocks", False)))
        tk.Checkbutton(
            toolbar,
            text="Burn Clocks (1st)",
            variable=self.clocks_var,
            command=lambda: self.engine.update_config(burn_clocks=self.clocks_var.get()),
            bg="#0b0d10",
            fg="#c9d1d9",
            selectcolor="#161b22",
            activebackground="#0b0d10",
            activeforeground="white",
            font=("Consolas", 8),
        ).pack(side="left", padx=(0, 8))

        self.skills_var = tk.BooleanVar(value=bool(self.config.data.get("advise_skills", False)))
        tk.Checkbutton(
            toolbar,
            text="Advise Skills",
            variable=self.skills_var,
            command=self._toggle_advise_skills,
            bg="#0b0d10",
            fg="#c9d1d9",
            selectcolor="#161b22",
            activebackground="#0b0d10",
            activeforeground="white",
            font=("Consolas", 8),
        ).pack(side="left", padx=(0, 8))

        self.btn_mode = tk.Button(
            toolbar,
            text="",
            command=self._toggle_mode,
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        )
        self.btn_mode.pack(side="left", padx=(4, 6))

        self.btn_second_brain = tk.Button(
            toolbar,
            text="",
            command=self._cycle_second_brain,
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        )
        self.btn_second_brain.pack(side="left", padx=(0, 6))

        tk.Button(
            toolbar,
            text="Re-ask Now",
            command=self.engine.reask_now,
            bg="#21262d",
            fg="#e6edf3",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        ).pack(side="right", padx=3)

        tk.Button(
            toolbar,
            text="Reset Session",
            command=self.engine.reset_session_async,
            bg="#21262d",
            fg="#f39c12",
            activebackground="#30363d",
            activeforeground="#f39c12",
            bd=0,
            font=("Consolas", 8),
            padx=8,
            pady=2,
        ).pack(side="right", padx=3)

        # Autoplay bar (F8 hotkey toggle + Dry-Run + Target Preview)
        auto_bar = tk.Frame(self, bg="#0b0d10")
        auto_bar.pack(fill="x", padx=10, pady=(0, 4))

        self.btn_autoplay = tk.Button(
            auto_bar,
            text="AUTOPLAY: OFF [F8]",
            command=self._toggle_autoplay,
            bg="#21262d",
            fg="#8b949e",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=10,
            pady=2,
        )
        self.btn_autoplay.pack(side="left", padx=(0, 8))

        self.dryrun_var = tk.BooleanVar(value=bool(self.config.data.get("autoplay_dry_run", False)))
        tk.Checkbutton(
            auto_bar,
            text="Dry-Run",
            variable=self.dryrun_var,
            command=self._toggle_dry_run,
            bg="#0b0d10",
            fg="#c9d1d9",
            selectcolor="#161b22",
            activebackground="#0b0d10",
            activeforeground="white",
            font=("Consolas", 8),
        ).pack(side="left", padx=(0, 6))

        self.rec_var = tk.BooleanVar(value=bool(self.config.data.get("record_screens", True)))
        tk.Checkbutton(
            auto_bar,
            text="Record Screens",
            variable=self.rec_var,
            command=self._toggle_record,
            bg="#0b0d10",
            fg="#55efc4",
            selectcolor="#161b22",
            activebackground="#0b0d10",
            activeforeground="white",
            font=("Consolas", 8),
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            auto_bar,
            text="Preview Targets",
            command=self._preview_targets,
            bg="#21262d",
            fg="#74b9ff",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8),
            padx=8,
            pady=2,
        ).pack(side="left", padx=4)

        tk.Label(
            auto_bar,
            text="F8 = Pause/Resume  |  Top-Left Corner = Emergency Stop",
            fg="#6e7681",
            bg="#0b0d10",
            font=("Consolas", 8),
        ).pack(side="right")

        # Parent Farmer config strip (visible only when Parent Farmer mode is active)
        self.parent_bar = tk.Frame(self, bg="#161b22", highlightbackground="#d29922", highlightthickness=1)
        tk.Label(
            self.parent_bar,
            text="Parent Schedule:",
            fg="#ffeaa7",
            bg="#161b22",
            font=("Consolas", 8, "bold"),
        ).pack(side="left", padx=(8, 4), pady=4)

        presets = self.engine.parent_catalog.schedule_presets
        self._preset_label_to_slug: dict[str, str] = {}
        self._preset_slug_to_label: dict[str, str] = {}
        preset_labels: list[str] = []
        for p in presets:
            slug = str(p.get("slug") or "")
            label = str(p.get("label") or slug)
            self._preset_label_to_slug[label] = slug
            self._preset_slug_to_label[slug] = label
            preset_labels.append(label)
        if not preset_labels:
            preset_labels = ["No Schedule (Free Train)"]
            self._preset_label_to_slug[preset_labels[0]] = "none"
            self._preset_slug_to_label["none"] = preset_labels[0]

        cur_pcfg = self.config.data.get("parent_config") or {}
        cur_slug = str(cur_pcfg.get("schedule_preset") or "none")
        self.parent_preset_var = tk.StringVar(
            value=self._preset_slug_to_label.get(cur_slug, preset_labels[0])
        )
        self.parent_preset_menu = tk.OptionMenu(
            self.parent_bar,
            self.parent_preset_var,
            *preset_labels,
            command=self._on_parent_preset_selected,
        )
        self.parent_preset_menu.configure(
            bg="#21262d",
            fg="#e6edf3",
            activebackground="#30363d",
            activeforeground="white",
            highlightthickness=0,
            bd=0,
            font=("Consolas", 8),
        )
        self.parent_preset_menu["menu"].configure(bg="#161b22", fg="#e6edf3", font=("Consolas", 8))
        self.parent_preset_menu.pack(side="left", padx=4, pady=3)

        self.parent_summary_lbl = tk.Label(
            self.parent_bar,
            text="",
            fg="#8b949e",
            bg="#161b22",
            font=("Consolas", 8),
        )
        self.parent_summary_lbl.pack(side="left", padx=6)

        tk.Button(
            self.parent_bar,
            text="⚙ Spark Filters",
            command=self._open_parent_filters_dialog,
            bg="#21262d",
            fg="#ffeaa7",
            activebackground="#30363d",
            activeforeground="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=2,
        ).pack(side="right", padx=6, pady=3)

        # Compact log strip
        self.log_box = tk.Text(
            self,
            height=4,
            bg="#0d1117",
            fg="#8b949e",
            font=("Consolas", 8),
            bd=0,
            relief="flat",
            state="disabled",
            wrap="word",
        )
        self.log_box.pack(fill="x", padx=10, pady=(0, 8))

        self._refresh_mode_ui()
        self._refresh_second_brain_ui()
        self._refresh_autoplay_ui()

    def get_screen_rect(self) -> Rect | None:
        try:
            return Rect(
                int(self.winfo_rootx()),
                int(self.winfo_rooty()),
                int(self.winfo_width()),
                int(self.winfo_height()),
            )
        except Exception:
            return None

    def _toggle_autoplay(self) -> None:
        if self.autoplayer is None:
            return
        self.autoplayer.set_enabled(not self.autoplayer.enabled, reason="Overlay toggle")

    def _toggle_dry_run(self) -> None:
        if self.autoplayer is None:
            return
        self.autoplayer.set_dry_run(self.dryrun_var.get())

    def _toggle_record(self) -> None:
        if self.recorder is None:
            return
        self.recorder.set_enabled(self.rec_var.get())
        st = "ON" if self.recorder.enabled else "OFF"
        self._append_log(f"[Recorder] Screen capture {st} ({self.recorder.session_dir.name})")

    def _preview_targets(self) -> None:
        if self.autoplayer is None:
            return
        ok, msg = self.autoplayer.save_calibration_preview()
        self._append_log(f"[Calibrate] {msg}" if ok else f"[Calibrate ERROR] {msg}")

    def _refresh_autoplay_ui(self) -> None:
        if self.autoplayer is None:
            self.btn_autoplay.configure(state="disabled")
            return
        if self.autoplayer.enabled:
            lbl = "AUTOPLAY: DRY-RUN [F8]" if self.autoplayer.dry_run else "AUTOPLAY: ON [F8]"
            bg = "#9e6a03" if self.autoplayer.dry_run else "#238636"
            self.btn_autoplay.configure(text=lbl, bg=bg, fg="white", activebackground=bg, activeforeground="white")
        else:
            self.btn_autoplay.configure(
                text="AUTOPLAY: OFF [F8]",
                bg="#21262d",
                fg="#8b949e",
                activebackground="#30363d",
                activeforeground="white",
            )

    # ------------------------------------------------------------------
    # Window interactions
    # ------------------------------------------------------------------
    def _start_move(self, event: tk.Event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_move(self, event: tk.Event) -> None:
        x = self.winfo_x() + (event.x - self._drag_x)
        y = self.winfo_y() + (event.y - self._drag_y)
        self.geometry(f"+{x}+{y}")

    def _toggle_advise_skills(self) -> None:
        self.engine.update_config(advise_skills=self.skills_var.get())
        self.engine.reask_now()

    def _cycle_second_brain(self) -> None:
        order = ("agy_smart", "agy", "gemini", "rules", "off")
        cur = str(self.config.data.get("second_brain_mode") or "agy").lower()
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "agy_smart"
        self.engine.update_config(second_brain_mode=nxt)
        self._refresh_second_brain_ui()
        self._append_log(f"2nd Brain -> {nxt.upper()}")
        self.engine.reask_now()

    def _refresh_second_brain_ui(self) -> None:
        mode = str(self.config.data.get("second_brain_mode") or "agy").lower()
        if mode == "agy_smart":
            self.btn_second_brain.configure(
                text="2ND BRAIN: AGY-SMART",
                bg="#0a5c4a",
                fg="#74ffdc",
                activebackground="#107c64",
                activeforeground="white",
            )
        elif mode == "agy":
            self.btn_second_brain.configure(
                text="2ND BRAIN: AGY-ALL",
                bg="#0b4f6c",
                fg="#74e3ff",
                activebackground="#126e94",
                activeforeground="white",
            )
        elif mode == "gemini":
            self.btn_second_brain.configure(
                text="2ND BRAIN: GEMINI",
                bg="#4a2c6b",
                fg="#d6a2ff",
                activebackground="#5f398a",
                activeforeground="white",
            )
        elif mode == "rules":
            self.btn_second_brain.configure(
                text="2ND BRAIN: RULES",
                bg="#134e4a",
                fg="#55efc4",
                activebackground="#1d6d68",
                activeforeground="white",
            )
        else:
            self.btn_second_brain.configure(
                text="2ND BRAIN: OFF",
                bg="#21262d",
                fg="#8b949e",
                activebackground="#30363d",
                activeforeground="white",
            )

    def _toggle_mode(self) -> None:
        cur = str(self.config.data.get("mode") or "scoremaxxer")
        nxt = "parent_farmer" if cur != "parent_farmer" else "scoremaxxer"
        self.engine.update_config(mode=nxt)
        self._refresh_mode_ui()
        label = "Parent Farmer" if nxt == "parent_farmer" else "Scoremaxxer"
        self._append_log(f"Switched mode -> {label}")

    def _refresh_mode_ui(self) -> None:
        is_parent = str(self.config.data.get("mode") or "scoremaxxer") == "parent_farmer"
        if is_parent:
            self.btn_mode.configure(
                text="MODE: PARENT FARMER",
                bg="#5c4310",
                fg="#ffeaa7",
                activebackground="#7a5a17",
                activeforeground="white",
            )
            pcfg = self.config.data.get("parent_config") or {}
            rc = len(pcfg.get("race_schedule") or {})
            f_txt = "All filters" if pcfg.get("filter_preset") == "all" else "Custom filters"
            self.parent_summary_lbl.configure(text=f"{rc} scheduled · {f_txt}")
            if not self.parent_bar.winfo_ismapped():
                self.parent_bar.pack(fill="x", padx=10, pady=(0, 4), before=self.log_box)
        else:
            self.btn_mode.configure(
                text="MODE: SCOREMAXXER",
                bg="#1b3a4b",
                fg="#74b9ff",
                activebackground="#245068",
                activeforeground="white",
            )
            if self.parent_bar.winfo_ismapped():
                self.parent_bar.pack_forget()

    def _on_parent_preset_selected(self, label: str) -> None:
        slug = self._preset_label_to_slug.get(label, "none")
        preset = self.engine.parent_catalog.preset_by_slug(slug)
        cur = dict(self.config.data.get("parent_config") or {})
        cur["schedule_preset"] = slug
        cur["race_schedule"] = dict((preset or {}).get("schedule") or {})
        norm = normalize_parent_config(
            cur,
            valid_turn_programs=self.engine.parent_catalog.valid_turn_programs or None,
        )
        self.engine.update_config(parent_config=norm)
        self._refresh_mode_ui()
        self._append_log(f"Parent preset -> {label} ({len(norm['race_schedule'])} races)")

    def _open_parent_filters_dialog(self) -> None:
        if self._parent_dialog is not None and self._parent_dialog.winfo_exists():
            self._parent_dialog.lift()
            return
        rows = self.engine.parent_catalog.filter_rows
        if not rows:
            self._append_log("Parent filter metadata not found (data/parent_races.json)")
            return

        dlg = tk.Toplevel(self)
        self._parent_dialog = dlg
        dlg.title("Parent Farmer — Spark Filters")
        dlg.configure(bg="#0b0d10")
        dlg.attributes("-topmost", True)
        dlg.geometry("760x440")

        cur_pcfg = dict(self.config.data.get("parent_config") or {})
        cur_masks = list(cur_pcfg.get("filter_masks") or PARENT_FILTER_FULL_MASKS)

        tk.Label(
            dlg,
            text="Select desired race/spark conditions (unchecked rows default to All)",
            fg="#c9d1d9",
            bg="#0b0d10",
            font=("Consolas", 9, "bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(10, 6))

        body = tk.Frame(dlg, bg="#0b0d10")
        body.pack(fill="both", expand=True, padx=12, pady=4)

        row_vars: list[list[tuple[int, tk.BooleanVar]]] = []
        for r_idx, row in enumerate(rows):
            mask = int(cur_masks[r_idx]) if r_idx < len(cur_masks) else PARENT_FILTER_FULL_MASKS[r_idx]
            rf = tk.Frame(body, bg="#12171e", highlightbackground="#262c36", highlightthickness=1)
            rf.pack(fill="x", pady=2)
            tk.Label(
                rf,
                text=f"{row.get('label', row.get('key', ''))}:",
                fg="#ffeaa7",
                bg="#12171e",
                font=("Consolas", 8, "bold"),
                width=16,
                anchor="w",
            ).pack(side="left", padx=(6, 4), pady=3)

            opts_frame = tk.Frame(rf, bg="#12171e")
            opts_frame.pack(side="left", fill="x", expand=True, pady=2)
            pairs: list[tuple[int, tk.BooleanVar]] = []
            for idx_opt, opt in enumerate(row.get("options") or []):
                bit = int(opt.get("bit", idx_opt))
                var = tk.BooleanVar(value=bool(mask & (1 << bit)))
                cb = tk.Checkbutton(
                    opts_frame,
                    text=str(opt.get("label") or bit),
                    variable=var,
                    bg="#12171e",
                    fg="#e6edf3",
                    selectcolor="#0b0d10",
                    activebackground="#12171e",
                    activeforeground="white",
                    font=("Consolas", 8),
                )
                cb.grid(row=idx_opt // 7, column=idx_opt % 7, sticky="w", padx=3)
                pairs.append((bit, var))
            row_vars.append(pairs)

        btn_bar = tk.Frame(dlg, bg="#0b0d10")
        btn_bar.pack(fill="x", padx=12, pady=8)

        def _set_all() -> None:
            for pairs in row_vars:
                for _bit, var in pairs:
                    var.set(True)

        def _save_and_close() -> None:
            new_masks: list[int] = []
            for r_idx, pairs in enumerate(row_vars):
                m = 0
                for bit, var in pairs:
                    if var.get():
                        m |= 1 << bit
                full = PARENT_FILTER_FULL_MASKS[r_idx] if r_idx < len(PARENT_FILTER_ROW_WIDTHS) else m
                new_masks.append(m if m > 0 else full)
            updated = dict(self.config.data.get("parent_config") or {})
            updated["filter_masks"] = new_masks
            updated["filter_preset"] = "all" if new_masks == list(PARENT_FILTER_FULL_MASKS) else "custom"
            norm = normalize_parent_config(
                updated,
                valid_turn_programs=self.engine.parent_catalog.valid_turn_programs or None,
            )
            self.engine.update_config(parent_config=norm)
            self._refresh_mode_ui()
            self._append_log(f"Saved Parent spark filters ({norm['filter_preset']})")
            dlg.destroy()

        tk.Button(
            btn_bar,
            text="Select All",
            command=_set_all,
            bg="#21262d",
            fg="#e6edf3",
            bd=0,
            font=("Consolas", 8),
            padx=10,
            pady=4,
        ).pack(side="left")

        tk.Button(
            btn_bar,
            text="Save & Apply",
            command=_save_and_close,
            bg="#238636",
            fg="white",
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=12,
            pady=4,
        ).pack(side="right")

        tk.Button(
            btn_bar,
            text="Cancel",
            command=dlg.destroy,
            bg="#21262d",
            fg="#c9d1d9",
            bd=0,
            font=("Consolas", 8),
            padx=10,
            pady=4,
        ).pack(side="right", padx=(0, 6))

    def _toggle_aot(self) -> None:
        self.aot = not self.aot
        self.attributes("-topmost", self.aot)
        self.btn_aot.configure(text="PIN: ON" if self.aot else "PIN: OFF")
        self.config.update(always_on_top=self.aot)

    def _cycle_opacity(self) -> None:
        levels = (0.96, 0.85, 0.72, 0.58)
        next_val = levels[0]
        for idx, val in enumerate(levels):
            if abs(self.opacity - val) < 0.04:
                next_val = levels[(idx + 1) % len(levels)]
                break
        self.opacity = next_val
        self.attributes("-alpha", self.opacity)
        self.btn_alpha.configure(text=f"{int(self.opacity * 100)}%")
        self.config.update(opacity=self.opacity)

    def _toggle_settings(self, force: bool | None = None) -> None:
        show = (not self._settings_visible) if force is None else bool(force)
        self._settings_visible = show
        if show:
            self.settings_frame.pack(fill="x", padx=10, pady=(0, 4), before=self.log_box)
        else:
            self.settings_frame.pack_forget()

    def _save_key(self) -> None:
        key = self.key_var.get().strip()
        self.engine.update_config(api_key=key)
        self._append_log("API key saved.")
        if key:
            self._toggle_settings(force=False)
            self.engine.reask_now()

    def _on_close(self) -> None:
        if self.recorder is not None:
            self.recorder.stop()
        if self.autoplayer is not None:
            self.autoplayer.stop()
        self.engine.close()
        self.destroy()

    def _append_log(self, msg: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        # Trim to last 40 lines
        lines = int(self.log_box.index("end-1c").split(".")[0])
        if lines > 40:
            self.log_box.delete("1.0", f"{lines - 40}.0")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Rendering updates from queue
    # ------------------------------------------------------------------
    def _poll_queue(self) -> None:
        try:
            while not self.ui_queue.empty():
                msg = self.ui_queue.get_nowait()
                self._handle_ui_event(msg)
        finally:
            self.after(80, self._poll_queue)

    def _handle_ui_event(self, msg: dict[str, Any]) -> None:
        etype = msg.get("type")

        if etype == "frida_status":
            st = msg.get("status")
            detail = msg.get("detail") or ""
            color = "#2ecc71" if st == "connected" else ("#e74c3c" if st == "error" else "#f39c12")
            short = "ATTACHED" if st == "connected" else ("ERROR" if st == "error" else "WAITING")
            self.frida_badge.configure(text=f"● FRIDA: {short}", fg=color)
            if detail:
                self._append_log(f"[Frida] {detail}")

        elif etype == "brain_status":
            st = msg.get("status")
            detail = msg.get("detail") or ""
            color = "#2ecc71" if st == "ready" else ("#e74c3c" if st in ("error", "no_key") else "#f39c12")
            self.brain_badge.configure(text=f"● BRAIN: {detail[:34]}", fg=color)

        elif etype == "key_updated":
            self.key_var.set(str(self.config.data.get("api_key") or ""))
            if msg.get("has_key"):
                self._toggle_settings(force=False)

        elif etype == "telemetry":
            self._render_telemetry(msg["data"])

        elif etype == "advice":
            self._render_advice(msg["advice"])

        elif etype == "event_view":
            self._current_event = msg.get("event")
            self._render_event_cards()

        elif etype == "autoplay_state":
            self._refresh_autoplay_ui()

        elif etype == "log":
            self._append_log(str(msg.get("message") or ""))

    def _render_advice(self, adv: Advice) -> None:
        accent = adv.color
        self.hero_accent.configure(bg=accent)
        self.hero_outer.configure(highlightbackground=accent)
        self.hero_headline.configure(text=adv.headline, fg="#ffffff")
        self.hero_subline.configure(text=adv.subline)

        self._highlight_facility = adv.highlight_facility
        self._highlight_choice = adv.highlight_choice_slot
        self._refresh_facility_highlights()
        self._render_event_cards()

    def _render_telemetry(self, t: dict[str, Any]) -> None:
        self.chara_lbl.configure(text=f"Trainee: {t['chara_name']}")
        self.scenario_lbl.configure(text=f"[{t['scenario_label']}]")

        extra = ""
        if "gm" in t:
            gm = t["gm"]
            lvls = gm["levels"]
            act = f" · Active: {gm['active_goddess']}" if gm["active_goddess"] else ""
            extra = f"Goddesses R:{lvls[0]} B:{lvls[1]} Y:{lvls[2]} · Frags {gm['fragments']}/15{act}"
        elif "live" in t:
            lv = t["live"]
            extra = f"Da:{lv['da']} Pa:{lv['pa']} Vo:{lv['vo']} Vi:{lv['vi']} Me:{lv['me']} · Songs:{lv['mastered']}"
        self.extra_scenario_lbl.configure(text=extra)

        vital = t["vital"]
        max_vital = max(1, t["max_vital"])
        e_color = "#55efc4" if vital >= 55 else ("#ffeaa7" if vital >= 35 else "#ff7675")
        self.energy_lbl.configure(text=f"Energy: {vital}/{max_vital}", fg=e_color)

        mood_name, _mood_col = MOOD_LABELS.get(t["mood"], ("?", "#c9d1d9"))
        summer = format_summer_countdown(t["turn"])
        self.turn_lbl.configure(
            text=f"  |  Turn: {t['turn']}  |  Summer: {summer}  |  Mood: {mood_name}  |  SP: {t['sp']}  |  Fans: {t['fans']:,}"
        )

        stats = t["stats"]
        facs = t["facilities"]
        for key, w in self.fac_widgets.items():
            cur_val, cap_val = stats.get(key, (0, 1200))
            rem = max(0, cap_val - cur_val)
            w["hdr"].configure(text=f"{w['display_name']}: {cur_val}")
            w["cap"].configure(text=f"{rem} to cap ({cap_val})")
            f = facs.get(key, {"stat": 0, "sp": 0, "energy": 0, "fail": 0})
            w["gains"].configure(text=f"Stat {f['stat']:+} · SP {f['sp']:+}")
            fail_str = f" · Fail {f['fail']}%" if f.get("fail", 0) > 0 else ""
            w["energy"].configure(text=f"Energy {f['energy']:+}{fail_str}")

        self._refresh_facility_highlights()

    def _refresh_facility_highlights(self) -> None:
        for key, w in self.fac_widgets.items():
            is_pick = self._highlight_facility == key
            bg = "#143022" if is_pick else "#12171e"
            border = "#2ecc71" if is_pick else "#262c36"
            thick = 2 if is_pick else 1
            w["card"].configure(bg=bg, highlightbackground=border, highlightthickness=thick)
            for lbl_key in ("hdr", "cap", "gains", "energy"):
                w[lbl_key].configure(bg=bg)

    def _render_event_cards(self) -> None:
        ev = self._current_event
        for card in self.choice_cards:
            card["frame"].grid_forget()

        if not ev or not ev.get("choices"):
            self.event_header.configure(text="Event: None active")
            return

        choices = ev["choices"]
        self.event_header.configure(text=f"Event: {ev['event_name']}")
        num = len(choices)
        for i in range(6):
            self.choices_frame.columnconfigure(i, weight=1 if i < num else 0)

        for c in choices:
            slot = int(c["slot"])
            idx = slot - 1
            if not (0 <= idx < len(self.choice_cards)):
                continue
            card = self.choice_cards[idx]
            is_pick = self._highlight_choice == slot
            bg = "#251838" if is_pick else "#12171e"
            hdr_bg = "#9b59b6" if is_pick else "#1f2630"
            border = "#d6a2ff" if is_pick else "#262c36"
            thick = 2 if is_pick else 1
            hdr_txt = f"★ CHOICE {slot} (SWEEPY PICK) ★" if is_pick else f"Choice {slot} (Idx {c['index']})"

            card["frame"].configure(bg=bg, highlightbackground=border, highlightthickness=thick)
            card["frame"].grid(row=0, column=idx, padx=4, pady=2, sticky="nsew")
            card["header"].configure(text=hdr_txt, bg=hdr_bg)
            for k in ("energy", "stats", "hints", "conds"):
                card[k].configure(bg=bg)

            if c["mapped"]:
                card["energy"].configure(text=c["energy"])
                card["stats"].configure(text=c["stats"])
                card["hints"].configure(text=c["hints"])
                card["conds"].configure(text=c["conditions"])
            else:
                card["energy"].configure(text="Outcome not mapped yet")
                card["stats"].configure(text="")
                card["hints"].configure(text="")
                card["conds"].configure(text="")

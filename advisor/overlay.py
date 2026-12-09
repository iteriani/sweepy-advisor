from __future__ import annotations

import queue
import tkinter as tk
from typing import Any

from advisor.config import AdvisorConfig
from advisor.formatter import Advice
from advisor.state_engine import AdvisorEngine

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

    def __init__(self, config: AdvisorConfig, engine: AdvisorEngine) -> None:
        super().__init__()
        self.config = config
        self.engine = engine
        self.ui_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        self.overrideredirect(True)
        self.geometry("900x560")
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
            text="Start or open a Grand Masters / Grand Live career in UmamusumePrettyDerby.exe",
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

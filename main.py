from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from advisor.autoplay import AutoPlayer
from advisor.config import AdvisorConfig, normalize_model_mode, normalize_parent_config
from advisor.formatter import Advice
from advisor.frida_hook import FridaInterceptor
from advisor.mdb import MasterDB
from advisor.parent_catalog import ParentCatalog
from advisor.recorder import ScreenRecorder
from advisor.state_engine import AdvisorEngine


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sweepy-advisor",
        description="Live Frida-powered Umamusume advisor overlay using the Sweepy brain server.",
    )
    parser.add_argument("--api-key", type=str, default=None, help="Sweepy API bearer key (saved to config.json)")
    parser.add_argument("--api-url", type=str, default=None, help="Sweepy API base URL (default: https://mayano.top/sweepy)")
    parser.add_argument("--process", type=str, default=None, help="Game process name (default: UmamusumePrettyDerby.exe)")
    parser.add_argument("--mdb", type=str, default=None, help="Path to master.mdb")
    parser.add_argument("--mode", type=str, default=None, help="Model mode: scoremaxxer or parent_farmer (Grand Masters)")
    parser.add_argument("--parent-preset", type=str, default=None, help="Parent Farmer race schedule preset slug")
    parser.add_argument("--parent-config", type=str, default=None, help="Path to Parent Farmer config JSON")
    parser.add_argument("--burn-clocks", action="store_true", help="Advise using alarm clocks to aim for 1st place")
    parser.add_argument("--autoplay", action="store_true", help="Start with experimental UI Autoplay enabled (F8 toggles)")
    parser.add_argument("--dry-run", action="store_true", help="Autoplay logs target coordinates without clicking")
    parser.add_argument("--preview-targets", action="store_true", help="Capture game window with click targets and exit")
    parser.add_argument("--second-brain", type=str, default=None, choices=("agy", "agy_smart", "gemini", "rules", "off"), help="Second Brain mode (default: agy)")
    parser.add_argument("--second-brain-model", "--gemini-model", dest="gemini_model", type=str, default=None, help="Model for Second Brain (default: gemini-4-hydrogen-low)")
    parser.add_argument("--cli", action="store_true", help="Run in terminal-only mode without the Tkinter overlay")
    parser.add_argument("--config", type=str, default=None, help="Custom path for config.json")
    return parser


def _run_cli_mode(config: AdvisorConfig, mdb: MasterDB, *, start_autoplay: bool = False) -> int:
    stop_ev = threading.Event()
    autoplayer_ref: list[AutoPlayer] = []

    def _on_event(ev: dict[str, Any]) -> None:
        if autoplayer_ref:
            autoplayer_ref[0].on_engine_event(ev)
        etype = ev.get("type")
        if etype == "frida_status":
            print(f"[Frida] {ev.get('status')}: {ev.get('detail')}", flush=True)
        elif etype == "brain_status":
            print(f"[Brain] {ev.get('status')}: {ev.get('detail')}", flush=True)
        elif etype == "telemetry":
            t = ev["data"]
            s = t["stats"]
            print(
                f"[State] {t['chara_name']} [{t['scenario_label']}] T{t['turn']} | "
                f"HP {t['vital']}/{t['max_vital']} | SP {t['sp']} | "
                f"SPD {s['speed'][0]} STA {s['stamina'][0]} POW {s['power'][0]} GUT {s['guts'][0]} WIT {s['wiz'][0]}",
                flush=True,
            )
        elif etype == "advice":
            adv: Advice = ev["advice"]
            line = f"\n>>> {adv.headline}"
            if adv.subline:
                line += f"\n    {adv.subline}"
            print(line + "\n", flush=True)
        elif etype == "log":
            print(f"[Log] {ev.get('message')}", flush=True)

    autoplayer = AutoPlayer(
        config,
        on_log=lambda msg: print(msg, flush=True),
    )
    if start_autoplay:
        autoplayer.set_enabled(True, reason="--autoplay CLI flag")
    autoplayer_ref.append(autoplayer)

    engine = AdvisorEngine(config, mdb, _on_event)
    hook = FridaInterceptor(
        config.data["process_name"],
        on_packet=engine.on_packet,
        on_status=lambda st, detail: _on_event({"type": "frida_status", "status": st, "detail": detail}),
        on_log=lambda msg: _on_event({"type": "log", "message": msg}),
    )

    def _sig(_signum: int, _frame: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    engine.check_brain_async()
    hook.start()
    print("Sweepy Advisor running in CLI mode (F8 toggles Autoplay). Press Ctrl+C to stop.", flush=True)
    try:
        while not stop_ev.is_set():
            time.sleep(0.25)
    finally:
        autoplayer.stop()
        hook.stop()
        engine.close()
    return 0


def _run_overlay_mode(config: AdvisorConfig, mdb: MasterDB, *, start_autoplay: bool = False) -> int:
    from advisor.overlay import AdvisorOverlay

    overlay_ref: list[AdvisorOverlay] = []
    autoplayer_ref: list[AutoPlayer] = []
    recorder_ref: list[ScreenRecorder] = []

    def _dispatch(ev: dict[str, Any]) -> None:
        if recorder_ref:
            recorder_ref[0].on_engine_event(ev)
        if autoplayer_ref:
            autoplayer_ref[0].on_engine_event(ev)
        if overlay_ref:
            overlay_ref[0].push_event(ev)

    get_ov_rect = lambda: overlay_ref[0].get_screen_rect() if overlay_ref else None

    recorder = ScreenRecorder(
        config,
        on_log=lambda msg: _dispatch({"type": "log", "message": msg}),
        get_overlay_rect=get_ov_rect,
    )
    recorder_ref.append(recorder)

    autoplayer = AutoPlayer(
        config,
        on_log=lambda msg: _dispatch({"type": "log", "message": msg}),
        on_state_change=lambda _en, _reason: _dispatch({"type": "autoplay_state"}),
        get_overlay_rect=get_ov_rect,
    )
    autoplayer_ref.append(autoplayer)

    engine = AdvisorEngine(config, mdb, _dispatch)
    overlay = AdvisorOverlay(config, engine, autoplayer=autoplayer, recorder=recorder)
    overlay_ref.append(overlay)

    if start_autoplay:
        autoplayer.set_enabled(True, reason="--autoplay flag")

    hook = FridaInterceptor(
        config.data["process_name"],
        on_packet=engine.on_packet,
        on_status=lambda st, detail: _dispatch({"type": "frida_status", "status": st, "detail": detail}),
        on_log=lambda msg: _dispatch({"type": "log", "message": msg}),
    )
    engine.check_brain_async()
    hook.start()
    try:
        overlay.mainloop()
    finally:
        recorder.stop()
        autoplayer.stop()
        hook.stop()
        engine.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = AdvisorConfig(args.config)
    patch: dict[str, Any] = {}
    if args.api_key:
        patch["api_key"] = args.api_key
    if args.api_url:
        patch["api_url"] = args.api_url
    if args.process:
        patch["process_name"] = args.process
    if args.mdb:
        patch["mdb_path"] = args.mdb
    if args.burn_clocks:
        patch["burn_clocks"] = True
    if args.dry_run:
        patch["autoplay_dry_run"] = True
    if args.second_brain:
        patch["second_brain_mode"] = args.second_brain
    if args.gemini_model:
        patch["second_brain_model"] = args.gemini_model
    if args.mode:
        patch["mode"] = normalize_model_mode(args.mode)
    if args.parent_config or args.parent_preset:
        p_cat = ParentCatalog()
        p_cfg = dict(config.data.get("parent_config") or {})
        if args.parent_config:
            loaded_p = json.loads(Path(args.parent_config).read_text(encoding="utf-8"))
            if isinstance(loaded_p, dict):
                p_cfg.update(loaded_p)
        if args.parent_preset:
            preset = p_cat.preset_by_slug(args.parent_preset)
            if preset is not None:
                p_cfg["race_schedule"] = dict(preset.get("schedule") or {})
                p_cfg["schedule_preset"] = str(preset.get("slug") or args.parent_preset)
        patch["parent_config"] = normalize_parent_config(
            p_cfg,
            valid_turn_programs=p_cat.valid_turn_programs or None,
        )
        if not args.mode:
            patch["mode"] = "parent_farmer"
    if patch:
        config.update(**patch)

    if args.preview_targets:
        ap = AutoPlayer(config)
        ok, msg = ap.save_calibration_preview()
        ap.stop()
        print(msg)
        return 0 if ok else 1

    mdb = MasterDB(config.data["mdb_path"])
    if args.cli:
        return _run_cli_mode(config, mdb, start_autoplay=bool(args.autoplay))
    return _run_overlay_mode(config, mdb, start_autoplay=bool(args.autoplay))


if __name__ == "__main__":
    sys.exit(main())

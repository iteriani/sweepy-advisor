# Sweepy Advisor

Play Umamusume manually while getting real-time move recommendations from the Sweepy Brain server (`https://mayano.top/sweepy`).

Combines:
- **Frida live traffic interception** from [`SweepTosher/dumper`](https://github.com/SweepTosher/dumper) (`Gallop.HttpHelper.DecompressResponse` & `CompressRequest` in `UmamusumePrettyDerby.exe`) — **no headless bot, no Steam token, no automated clicks**.
- **Sweepy Brain protocol & state stripper** from [`SweepTosher/umamusume-sweepy`](https://github.com/SweepTosher/umamusume-sweepy) — supports **Grand Live** (`scenario_id=3`) and **Grand Masters** (`scenario_id=5`, including async job polling and **Parent Farmer** mode with race schedule presets & spark filters).
- **Human-readable overlay** powered by your local `master.mdb` — tells you exactly which training, rest, outing, infirmary, race (+ running style & clock advice), event choice (plus `dumper`'s live outcome predictions), Grand Live lesson/song slot, Grand Masters Goddess Wisdom, or skills to pick.

## Quick Start

```powershell
python -m pip install -r requirements.txt
python main.py
```

Or run in terminal-only mode:

```powershell
python main.py --cli
```

## Notes

- Your API key is stored locally in `config.json` (or via `SWEEPY_API_KEY` / `--api-key`). You can also click **⚙ KEY -> Get Free Key** in the overlay to request one automatically.
- Launch `UmamusumePrettyDerby.exe` and open/continue a **Grand Live** or **Grand Masters** career — Frida attaches automatically and the hero banner updates after every turn or event.
- If you ever deviate from Sweepy's recommendation or the brain gets out of sync, click **Reset Session** or **Re-ask Now** in the overlay.

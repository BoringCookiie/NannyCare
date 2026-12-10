"""Etape 3 — Generation du rapport matinal local (Markdown, zero image) depuis un journal de nuit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.morning_report_v0 import generate_morning_report_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description="Genere un rapport matinal Markdown local (sans image).")
    ap.add_argument("--night-log", type=str, default="artifacts_air/metrics/step2_simulated_night_log.json")
    ap.add_argument("--output", type=str, default="reports_air/morning_report_sim_v0.md")
    ap.add_argument("--start-clock", type=str, default="22:00:00")
    args = ap.parse_args()

    log_path = Path(args.night_log)
    data = json.loads(log_path.read_text(encoding="utf-8"))
    records = data.get("records", [])
    events = data.get("events", [])
    scen_id = str(data.get("scenario_id", "nuit_v0"))

    md = generate_morning_report_markdown(
        records=records,
        events=events,
        title=f"Rapport matinal NANNYCARE — {scen_id} (synthétique)",
        scenario_nature="mixte (clips AIR réels + segments injectés synthétiques)",
        start_clock=args.start_clock,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(md, encoding="utf-8")
    print(f"Rapport matinal ecrit : {out_p} ({len(md)} caracteres, {len(events)} alertes, 0 image)")


if __name__ == "__main__":
    main()

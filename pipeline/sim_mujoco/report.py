#!/usr/bin/env python3
"""The acceptance report of the simulation (2026-12-17): for each replayed attempt the robot-vs-simulation figure
(compare.py), the features (sysid.py) side by side and the film (render.py); one self-contained HTML page (Polish).

  .venv/bin/python -I report.py --out out/report.html --fit out/<a> --fit out/<b> --check out/<c> ... [--params p]
"""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sysid  # noqa: E402

NAMES = {"air_lag": "lag of the descent in the air [mm]", "flat_lag": "lag of the slide on the metal [mm]",
         "flat_along": "force along, on the metal (live) [N]", "flat_down": "force down, on the metal (live) [N]",
         "rise": "rise of the tip on the jack housing [mm]",
         "first_stall": "first stall (step-over), from the hole [mm]", "step_overs": "step-overs",
         "pin_stalls": "stalls on the pin / edge", "inserted": "inserted", "outcomes": "line results"}


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "–"
    return html.escape(str(v))


def section(run: Path, role: str) -> str:
    src = json.loads((run / "source.json").read_text())
    params = json.loads((run / "params.json").read_text())
    real_csv = Path(src["real_csv"])
    r = sysid.features(real_csv, real_csv.with_suffix(".live.csv"), Path(src["real_json"]), params["slide_dir_deg"])
    s = sysid.features(run / "sim.csv", run / "sim.live.csv", run / "sim.json", params["slide_dir_deg"])
    rows = "".join(f"<tr><td>{NAMES.get(k, k)}</td><td>{fmt(r[k])}</td><td>{fmt(s.get(k))}</td></tr>" for k in r)
    png = run / "compare.png"
    img = (f'<img src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}">' if png.exists() else "")
    mp4 = run / "sim.mp4"
    vid = (f'<video controls muted loop src="data:video/mp4;base64,{base64.b64encode(mp4.read_bytes()).decode()}">'
           f'</video>' if mp4.exists() else "")
    title = f"{real_csv.parent.name}, attempt {src['attempt']}"
    return (f"<section><h2>{html.escape(title)} <small>({role})</small></h2>"
            f"<table><tr><th>feature</th><th>robot</th><th>simulation</th></tr>{rows}</table>{img}{vid}</section>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fit", type=Path, action="append", default=[], help="a replay used for the identification")
    ap.add_argument("--check", type=Path, action="append", default=[], help="a replay the identification never saw")
    ap.add_argument("--params", type=Path, help="the identified parameters (sysid best.json)")
    ap.add_argument("--intro", default="")
    a = ap.parse_args()
    parts = [section(r, "fitted") for r in a.fit] + [section(r, "held out") for r in a.check]
    params = ""
    if a.params and a.params.exists():
        best = json.loads(a.params.read_text())
        params = "<h2>Identified parameters</h2><pre>" + html.escape(json.dumps(best["scene"], indent=1)) + "</pre>"
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>DC jack: robot vs simulation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1300px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;margin:1em 0}}td,th{{border:1px solid #ccc;padding:3px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img,video{{max-width:100%;display:block;margin:1em 0}}
section{{border-top:2px solid #ddd;margin-top:2em}}small{{color:#777;font-weight:normal}}</style></head><body>
<h1>DC plug insertion: robot vs simulation</h1>{a.intro}{params}{''.join(parts)}</body></html>"""
    a.out.write_text(page)
    print(a.out)


if __name__ == "__main__":
    main()

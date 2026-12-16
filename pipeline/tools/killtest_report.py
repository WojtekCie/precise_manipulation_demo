#!/usr/bin/env python3
"""Kill test report (2026-12-13; plan: ~/rl_manip_rl/docs/killtest_plan_2026-12-13.md).

Reads <session>/campaign/results.csv (the rows `campaign start --test` tagged with arm / block), each insert's run
folder (summary.yaml; attempt_k.csv phases; trial_k/result.json) and the extract that followed it, and writes
<session>/campaign/killtest_report.md (also printed):
  - per block x arm on the arm clearance (0.2 mm): first try, eventual, tries, insert time, post-dip time, the first
    attempt's failure stage (search: no dip / missed / shallow; post-dip: jammed / timeout / fault), extract contact;
  - the 1 mm transit holes (b0) per block;
  - board protection: corner-in starts, refusals, the peak force per insert (attempt logs), the contact trials' wrench
    peaks and faults; an ALERT line for any insert that started on the board, went over ALERT_FORCE_N or had a force / torque
    abort;
  - the verdicts, by the rules fixed before the run (VERDICT_RULES below).

  ~/pose-refinement/.venv/bin/python pipeline/tools/killtest_report.py [SESSION_DIR] [--no-phases]
  (any interpreter with PyYAML; default SESSION_DIR: sessions/current)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import yaml

WORKSPACE = Path(__file__).resolve().parents[2]
POST_DIP = {25, 17, 18, 27}  # Funnel, Upright, Hold (B0), Contact (B3d / RL episode): tilt_slide.h Phase
SEARCH_OUT = {"missed", "shallow", "no_dip"}
POSTDIP_OUT = {"jammed", "timeout", "fault"}
# The rules, fixed before the run (plan §5). First try = inserted on the first physical try.
VERDICT_RULES = {
    "K1_script_first_try_min": 0.95,  # block S, scripts (b0 + b3d) pooled, 0.2 mm: >= this -> KILL-1
    "K2_script_ok_min": 0.90,         # blocks T*, min(b0, b3d) first try >= this -> KILL-2a (no headroom)
    "K2_rl_minus_b3d": 0.15,          # GO-2 needs rl - b3d >= this
    "K2_rl_minus_b0": 0.10,           # ... and rl - b0 >= this
}
# Board protection: an insert above this peak force, or one that started on the board (not corner-in), is an ALERT
# (the agent stops and asks). 2026-12-12: contact trials peaked at 24.3 N (476); the Nov b0 successes at 31 N.
ALERT_FORCE_N = 35.0
LOAD_FAULTS = ("fault:force", "fault:torque")  # the contact arms' load aborts (contact_abort_force_n 35 N, 8 Nm)


class _L(yaml.SafeLoader):
    pass


def _load_yaml(path: Path):
    try:
        return yaml.load(path.read_text(), Loader=_L)
    except Exception:
        return None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided exact p that arm 1's rate exceeds arm 2's (hypergeometric tail)."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    K, N = k1 + k2, n1 + n2
    denom = math.comb(N, K)
    return sum(math.comb(n1, x) * math.comb(n2, K - x) for x in range(k1, min(n1, K) + 1)) / denom


def attempt_stats(path: Path) -> tuple[dict[int, float], float | None]:
    """An attempt log's seconds per phase, and its peak |external force| beyond the free-air value (the Move phase's
    median; 50 ms means against single-tick spikes): the load on the board and the hole."""
    out: collections.Counter = collections.Counter()
    phases, forces = [], []
    try:
        with path.open() as f:
            r = csv.reader(f)
            head = next(r)
            col = head.index("phase")
            fcols = [head.index(c) for c in ("f_ext_fx", "f_ext_fy", "f_ext_fz")]
            for row in r:
                ph = int(float(row[col]))
                out[ph] += 1
                phases.append(ph)
                forces.append([float(row[c]) for c in fcols])
    except Exception:
        return {}, None
    peak = None
    if forces:
        fr = [f for f, ph in zip(forces, phases) if ph == 10]
        base = [st.median(c) for c in zip(*fr)] if len(fr) > 50 else [st.mean(c) for c in zip(*forces[:200])]
        mag = [math.dist(f, base) for f, ph in zip(forces, phases) if ph != 10]
        if mag:
            w = 50
            run, acc = [], 0.0
            for i, m in enumerate(mag):
                acc += m - (mag[i - w] if i >= w else 0.0)
                run.append(acc / min(i + 1, w))
            peak = max(run)
    return {k: v / 1000.0 for k, v in out.items()}, peak


def first_attempt_outcome(summary: dict, run_dir: Path) -> str:
    """The first tilt-search attempt's outcome (contact trials: the episode's), 'inserted' when it went in."""
    atts = [a for a in (summary or {}).get("attempts") or [] if a.get("method") not in ("touch", "plunge")]
    if not atts:
        plunge = [a for a in (summary or {}).get("attempts") or [] if a.get("method") == "plunge"]
        return "inserted" if plunge and plunge[0].get("inserted") else "none"
    a = atts[0]  # its first line: the first physical try (campaign.tries counts the lines)
    k = a.get("attempt", 1)
    trial = run_dir / f"trial_{k}" / "result.json"
    if trial.exists():  # a contact episode (b3d / rl): its own outcome
        try:
            out = json.loads(trial.read_text()).get("outcome") or ""
            if out == "success":
                return "inserted"
            if out:
                return out
        except Exception:
            pass
    outs = a.get("outcomes") or []
    if outs:
        return str(outs[0])
    return "inserted" if a.get("inserted") else f"stage:{a.get('stage')}"


def stage_of(outcome: str) -> str:
    if outcome == "inserted":
        return "ok"
    base = outcome.split(":", 1)[0]
    if base in SEARCH_OUT:
        return "search"
    if base in POSTDIP_OUT:
        return "post-dip"
    return "other"


def insert_record(row: dict, session: Path, phases: bool, extracts: list[dict]) -> dict:
    run_dir = session / "insert" / row["run"].split("+")[-1]
    summary = _load_yaml(run_dir / "summary.yaml") or {}
    ok = int(row["ok"] or 0) == 1
    tries = int(row["tries"]) if row.get("tries") not in (None, "") else 0
    first = ok and tries == 1
    outcome = "inserted" if first else first_attempt_outcome(summary, run_dir)
    if not first and outcome == "inserted":
        outcome = "other:first try not counted"  # e.g. a posture retry: results.csv's tries rule
    post, force = None, None
    if phases:
        ins = [a for a in summary.get("attempts") or [] if a.get("inserted") and a.get("method") not in ("touch",)]
        k_ins = ins[-1].get("attempt", 1) if ok and ins else None
        for path in sorted(run_dir.glob("attempt_*.csv")):
            ph, peak = attempt_stats(path)
            if peak is not None:
                force = peak if force is None else max(force, peak)
            if k_ins is not None and path.name == f"attempt_{k_ins}.csv" and ph:
                post = sum(v for p, v in ph.items() if p in POST_DIP)
    plan = _load_yaml(run_dir / "plan.yaml") or {}
    trials = []
    for path in sorted(run_dir.glob("trial_*/result.json")):
        try:
            trials.append(json.loads(path.read_text()))
        except Exception:
            pass
    wrench = [float(tr["wrench_peak"]) for tr in trials if tr.get("wrench_peak") is not None]
    faults = [str(tr.get("outcome")) for tr in trials if str(tr.get("outcome") or "").startswith("fault")]
    contact = None
    for e in extracts:  # the next extract of this shape from this hole
        if e["shape"] == row["shape"] and e["hole"] == row["hole"] and e["time"] > row["time"]:
            m = re.search(r"contact ([+-]?[\d.]+) mm", e.get("note") or "")
            contact = float(m.group(1)) if m else None
            break
    tp = summary.get("test_plane") or {}
    return {"block": row["block"], "arm": row["arm"], "shape": row["shape"], "hole": row["hole"],
            "clearance": row["hole"][len(row["shape"]) + 1:], "ok": ok, "first": first, "tries": tries,
            "dur": float(row["duration_s"]) if row.get("duration_s") else None, "post": post,
            "outcome": outcome, "stage": stage_of(outcome), "contact": contact,
            "bias_applied": tp.get("applied") if tp else None, "run": row["run"],
            "corner_in": bool(plan.get("corner_in_m")) if plan else None, "refused": summary.get("corner_in_refused"),
            "force": force, "wrench": max(wrench) if wrench else None, "faults": faults}


def cell_line(label: str, recs: list[dict]) -> str:
    n = len(recs)
    if not n:
        return f"| {label} | 0 | | | | | | | |"
    k1 = sum(r["first"] for r in recs)
    ke = sum(r["ok"] for r in recs)
    lo, hi = wilson(k1, n)
    tr = st.mean(r["tries"] for r in recs)
    dur = [r["dur"] for r in recs if r["dur"] is not None]
    post = [r["post"] for r in recs if r["post"] is not None]
    fails = collections.Counter(r["stage"] for r in recs if r["stage"] != "ok")
    contact = [r["contact"] for r in recs if r["contact"] is not None]
    return (f"| {label} | {n} | {k1} ({100 * k1 / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f}) | {100 * ke / n:.0f}% | "
            f"{tr:.2f} | {st.mean(dur) if dur else float('nan'):.1f} | "
            f"{st.median(post) if post else float('nan'):.2f} | "
            f"{fails.get('search', 0)} / {fails.get('post-dip', 0)} / {fails.get('other', 0)} | "
            f"{st.median(contact) if contact else float('nan'):+.2f} |")


def rate(recs: list[dict]) -> tuple[int, int]:
    return sum(r["first"] for r in recs), len(recs)


def verdicts(cells: dict, blocks: list[str]) -> list[str]:
    """cells[(block, arm)] = records on the arm clearance. Returns the verdict lines (rules: VERDICT_RULES)."""
    R = VERDICT_RULES
    out = []
    # K1: stripped sensing
    if "S" in blocks:
        sk, sn = map(sum, zip(rate(cells.get(("S", "b0"), [])), rate(cells.get(("S", "b3d"), []))))
        if sn == 0:
            out.append("K1 (stripped sensing): no data yet")
        else:
            p = sk / sn
            lo, hi = wilson(sk, sn)
            fails = [r for a in ("b0", "b3d") for r in cells.get(("S", a), []) if not r["first"]]
            search = sum(1 for r in fails if r["stage"] == "search")
            if p >= R["K1_script_first_try_min"]:
                out.append(f"K1 KILL-1: the scripts (b0 + b3d) keep {sk}/{sn} ({100 * p:.0f}%, {100 * lo:.0f}-"
                           f"{100 * hi:.0f}) first try without the board touch / centre touches: no practical "
                           f"headroom for RL from stripping sensing")
            else:
                out.append(f"K1 HEADROOM-1: the scripts drop to {sk}/{sn} ({100 * p:.0f}%) first try without the "
                           f"touch; {search} of {len(fails)} misses are search-stage (no dip / missed / shallow), which "
                           f"a contact-phase policy cannot recover")
    # K2: plane tilt
    tb = [b for b in blocks if b.startswith("T")]
    if not tb:
        out.append("K2 (plane tilt): not run on the robot (no T blocks: board protection, 2026-12-12); the sim's "
                   "result stands alone")
    if tb:
        pooled = {a: [r for b in tb for r in cells.get((b, a), [])] for a in ("b0", "b3d", "rl")}
        (k0, n0), (k3, n3), (kr, nr) = rate(pooled["b0"]), rate(pooled["b3d"]), rate(pooled["rl"])
        if min(n0, n3, nr) == 0:
            out.append("K2 (plane tilt): not every arm has data yet")
        else:
            p0, p3, pr = k0 / n0, k3 / n3, kr / nr
            line = (f"pooled {', '.join(tb)}: rl {kr}/{nr} ({100 * pr:.0f}%), b3d {k3}/{n3} ({100 * p3:.0f}%), "
                    f"b0 {k0}/{n0} ({100 * p0:.0f}%); one-sided exact p rl > b3d {fisher_greater(kr, nr, k3, n3):.3f}, "
                    f"rl > b0 {fisher_greater(kr, nr, k0, n0):.3f}")
            if min(p0, p3) >= R["K2_script_ok_min"]:
                out.append(f"K2 KILL-2a: no headroom: the scripts survive the plane tilt ({line})")
            elif pr - p3 >= R["K2_rl_minus_b3d"] and pr - p0 >= R["K2_rl_minus_b0"]:
                out.append(f"K2 GO-2: the sim's robustness gain transfers ({line})")
            else:
                out.append(f"K2 KILL-2b: the scripts degrade but RL's gain is below the bar "
                           f"(+{100 * R['K2_rl_minus_b3d']:.0f} over b3d, +{100 * R['K2_rl_minus_b0']:.0f} over b0) ({line})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", nargs="?", default=str(WORKSPACE / "sessions" / "current"))
    ap.add_argument("--no-phases", action="store_true", help="skip the 1 kHz phase logs (post-dip times)")
    a = ap.parse_args()
    session = Path(a.session).resolve()
    state = _load_yaml(session / "campaign" / "state.yaml") or {}
    test = state.get("test")
    if not test:
        print(f"{session}: no kill test in campaign/state.yaml", file=sys.stderr)
        return 2
    rows = list(csv.DictReader((session / "campaign" / "results.csv").open()))
    extracts = [r for r in rows if r["role"] == "extract"]
    recs = [insert_record(r, session, not a.no_phases, extracts) for r in rows if r["role"] == "insert" and r.get("block")]
    blocks = [b["name"] for b in test["blocks"]]
    arm_cl = test["arm_clearances"]
    cells = collections.defaultdict(list)
    for r in recs:
        cells[(r["block"], r["arm"], r["clearance"])].append(r)
    arm_cells = {(b, arm): v for (b, arm, cl), v in cells.items() if cl in arm_cl}

    head = ("| cell | n | first try (95% CI) | eventual | tries | insert s | post-dip s (med, ok) | "
            "1st-try fails search / post-dip / other | extract contact mm (med) |\n|---|---|---|---|---|---|---|---|---|")
    lines = [f"# Kill test report: {test['name']}", "",
             f"Session `{session.name}`; {len(recs)} test inserts; state: round {state.get('round')}/"
             f"{state.get('rounds')}. Arms {', '.join(test['arms'])} on {', '.join(arm_cl)}; blocks " +
             ", ".join(f"{b['name']} x{b['rounds']}" for b in test["blocks"]) + ".", "",
             f"## Arms on {', '.join(arm_cl)}", "", head]
    for b in blocks:
        for arm in test["arms"]:
            if (b, arm) in arm_cells:
                lines.append(cell_line(f"{b} {arm}", arm_cells[(b, arm)]))
    lines += ["", "## By shape (first try / n)", "",
              "| block | arm | " + " | ".join(state.get("shapes") or []) + " |",
              "|---|---|" + "---|" * len(state.get("shapes") or [])]
    for b in blocks:
        for arm in test["arms"]:
            v = arm_cells.get((b, arm), [])
            if v:
                lines.append(f"| {b} | {arm} | " + " | ".join(
                    f"{sum(r['first'] for r in v if r['shape'] == s)}/{sum(1 for r in v if r['shape'] == s)}"
                    for s in state.get("shapes") or []) + " |")
    other = sorted({cl for (_, _, cl) in cells if cl not in arm_cl})
    if other:
        lines += ["", f"## Transit holes ({', '.join(other)}, b0)", "", head]
        for b in blocks:
            for cl in other:
                if (b, "b0", cl) in cells:
                    lines.append(cell_line(f"{b} {cl}", cells[(b, "b0", cl)]))
    fails = [r for r in recs if not r["first"]]
    if fails:
        lines += ["", "## First-try misses: the first try's outcome", "", "| block | arm | hole | outcome | run |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r['block']} | {r['arm']} | {r['hole']} | {r['outcome']} | {r['run']} |" for r in fails]
    board_head = ("| cell | n | corner-in starts | refused | peak force N (max) | contact wrench peak N (max) | "
                  "contact faults |\n|---|---|---|---|---|---|---|")
    lines += ["", "## Board protection", "", board_head]
    fmt = lambda v: f"{max(v):.1f}" if v else "-"
    for (b, arm, cl), v in sorted(cells.items(), key=lambda kv: (blocks.index(kv[0][0]), kv[0][2], kv[0][1])):
        lines.append(f"| {b} {arm} {cl} | {len(v)} | {sum(1 for r in v if r['corner_in'])}/{len(v)} | "
                     f"{sum(1 for r in v if r['refused'])} | {fmt([r['force'] for r in v if r['force'] is not None])} | "
                     f"{fmt([r['wrench'] for r in v if r['wrench'] is not None])} | "
                     f"{sum(len(r['faults']) for r in v)} |")
    alerts = [f"{r['run']} ({r['hole']}, {r['arm']}): started on the board, not corner-in" for r in recs
              if r["corner_in"] is False]
    alerts += [f"{r['run']} ({r['hole']}, {r['arm']}): peak force {r['force']:.1f} N > {ALERT_FORCE_N:g} N" for r in recs
               if r["force"] is not None and r["force"] > ALERT_FORCE_N]
    alerts += [f"{r['run']} ({r['hole']}, {r['arm']}): contact abort {f}" for r in recs for f in r["faults"]
               if f in LOAD_FAULTS]
    lines += [""] + ([f"**ALERT:** {a}" for a in alerts] if alerts else
                     [f"No alerts: every test insert started corner-in, stayed under {ALERT_FORCE_N:g} N and had no "
                      f"force / torque abort."])
    not_applied = [r for r in recs if r["bias_applied"] is False]
    if not_applied:
        lines += ["", f"**Warning:** the plane tilt was NOT applied in {len(not_applied)} insert(s) (no board plane): "
                  + ", ".join(r["run"] for r in not_applied)]
    lines += ["", "## Verdicts (rules fixed before the run)", ""]
    lines += [f"- {v}" for v in verdicts(arm_cells, blocks)]
    text = "\n".join(lines) + "\n"
    (session / "campaign" / "killtest_report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

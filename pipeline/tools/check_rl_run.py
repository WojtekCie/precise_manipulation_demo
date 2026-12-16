#!/usr/bin/env python3
"""Post-run D3 RL / B3d observation and safety-envelope validator (`trial_log_schema v1`).

Ported from rl_manip_rl/scripts/d3/check_run.py to run directly on the robot PC without PyTorch.

Usage:
    ./pipeline/tools/check_rl_run.py                     # checks all trial_* dirs in the newest RL insert run
    ./pipeline/tools/check_rl_run.py <insert_run_dir>    # checks all trial_* dirs in a specific insert run
    ./pipeline/tools/check_rl_run.py <trial_dir>         # checks a single trial directory (policy_15hz.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", "All-NaN slice")

WORKSPACE = Path(__file__).resolve().parents[2]
ROBOT_SESSION = WORKSPACE / "pipeline" / "robot_session"
DATA_DIR = Path(__file__).resolve().parent / "rl_check_data"
DEFAULT_POLICY = ROBOT_SESSION / "policies" / "ft2_hd_520.txt"

STEPS = 31  # handoff + 30 steps (~2 s at 15 Hz)
NAMES = (
    ["pos_d", "pos_across", "pos_z", "lead_h", "tip_h", "tilt_across", "tilt_d", "yaw",
     "v_d", "v_across", "v_z", "w_across", "w_d", "w_z",
     "lag_d", "lag_across", "lag_z", "rlag_across", "rlag_d", "rlag_z",
     "f_d", "f_across", "f_z", "ph_funnel", "ph_upright", "ph_press"]
    + [f"prev_a{j}" for j in range(10)]
)
JUMP = {"p": 0.010, "tilt_deg": 8.0, "yaw_deg": 3.0, "ff": 25.0}  # rl_io_spec v2 §9 per-step limits
PREV0 = {
    "vi": np.array([0, 0, 0, 0, 0, 0, 0.75, 0.75, 0.75, 0.0]),
    "fk": np.array([0, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 0.0]),
}


def envelope(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.nanpercentile(x, 0.5, axis=0), np.nanpercentile(x, 99.5, axis=0)
    pad = 0.1 * (hi - lo) + 1e-6
    return lo - pad, hi + pad


def load_norm_from_policy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read norm_mean, norm_std, norm_eps directly from an exported policy_v3 .txt file."""
    blocks: dict[str, np.ndarray] = {}
    wanted = {"norm_mean", "norm_std", "norm_eps"}
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s or s == "policy_v3" or s.startswith("meta "):
                continue
            parts = s.split()
            name = parts[0]
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                rows, cols = int(parts[1]), int(parts[2])
                val_line = next(f).strip()
                if name in wanted:
                    arr = np.fromstring(val_line, sep=" ", dtype=np.float64)
                    if arr.size != rows * cols:
                        raise ValueError(f"{path}: block {name} expected {rows * cols} values, got {arr.size}")
                    blocks[name] = arr
                    if wanted.issubset(blocks):
                        break
    missing = wanted - blocks.keys()
    if missing:
        raise ValueError(f"{path}: missing normaliser blocks: {sorted(missing)}")
    mean = blocks["norm_mean"].ravel()
    std = blocks["norm_std"].ravel() + float(blocks["norm_eps"].ravel()[0])
    if mean.shape != (36,) or std.shape != (36,):
        raise ValueError(f"{path}: expected 36-dim normaliser, got {mean.shape} / {std.shape}")
    return mean, std


def load_norm(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix == ".npz":
        d = np.load(path)
        return d["mean"], d["std"]
    return load_norm_from_policy(path)


def resolve_policy_path(header: dict, cli_policy: Path | None) -> Path:
    if cli_policy is not None:
        return cli_policy
    rel = (header.get("policy") or {}).get("file")
    if rel:
        p = Path(rel)
        if p.is_absolute() and p.exists():
            return p
        cand = ROBOT_SESSION / p
        if cand.exists():
            return cand
    return DEFAULT_POLICY


def trial_obs(trial: Path) -> tuple[np.ndarray, str, dict, dict]:
    with (trial / "policy_15hz.csv").open() as f:
        rows = list(csv.DictReader(f))
    obs = np.array([[float(r[f"obs_{j}"]) for j in range(36)] for r in rows[:STEPS]])
    header = json.loads((trial / "header.json").read_text()) if (trial / "header.json").exists() else {}
    result = json.loads((trial / "result.json").read_text()) if (trial / "result.json").exists() else {}
    shape = (header.get("peg") or {}).get("shape") or "unknown"
    return obs, shape, header, result


def check(obs: np.ndarray, shape: str, mode: str, mean: np.ndarray, std: np.ndarray,
          result: dict) -> tuple[int, list[str]]:
    S = np.load(DATA_DIR / "sim_obs.npz")
    R = np.load(DATA_DIR / "reallog_obs.npz")
    sim = S[f"{shape}_obs"] if f"{shape}_obs" in S.files else np.concatenate([S[f"{s}_obs"] for s in S["shapes"]])
    rob = R["obs"]
    msgs, level = [], 0

    def flag(lv: int, text: str) -> None:
        nonlocal level
        level = max(level, lv)
        msgs.append(("WARN " if lv == 1 else "FAIL ") + text)

    if len(obs) == 0:
        flag(2, "policy_15hz.csv has 0 rows")
        return level, msgs

    if not np.isfinite(obs[0]).all():
        flag(2, f"non-finite handoff observation: channels {np.flatnonzero(~np.isfinite(obs[0])).tolist()}")
    if not np.allclose(obs[0, 23:26], (1, 0, 0)):
        flag(2, f"phase one-hot at the handoff {obs[0, 23:26]} (expected funnel)")
    if not np.allclose(obs[0, 26:36], PREV0[mode], atol=1e-6):
        flag(2, f"prev_action at the handoff {obs[0, 26:36].round(3)} (expected {PREV0[mode]})")

    for window, ks in (("handoff", [0]), ("0-2 s funnel", list(range(1, min(STEPS, len(obs)))))):
        if not ks:
            continue
        o = obs[ks]
        if window != "handoff":
            o = o[o[:, 23] == 1.0]
            if not len(o):
                continue
        s = sim[:, ks].reshape(-1, 36)
        r = rob[:, ks].reshape(-1, 36)
        if window != "handoff":
            s, r = s[s[:, 23] == 1.0], r[r[:, 23] == 1.0]
        slo, shi = envelope(s)
        rlo, rhi = envelope(r)
        for j in range(26):
            x = o[:, j]
            x = x[np.isfinite(x)]
            if not len(x):
                continue
            out_sim = (x < slo[j]) | (x > shi[j])
            out_rob = (x < rlo[j]) | (x > rhi[j])
            z = np.abs((x - mean[j]) / std[j]).max()
            worst = x[np.argmax(np.abs(x - (slo[j] + shi[j]) / 2))]
            if window == "handoff" and out_sim.any() and out_rob.any():
                flag(2, f"{window} {j} {NAMES[j]} = {worst:+.3f}: outside sim [{slo[j]:+.3f}, {shi[j]:+.3f}] "
                        f"and robot history [{rlo[j]:+.3f}, {rhi[j]:+.3f}]")
            elif out_sim.mean() > 0.2 or out_rob.mean() > 0.2 or (window == "handoff" and (out_sim.any() or out_rob.any())):
                flag(1, f"{window} {j} {NAMES[j]}: {out_sim.mean():.0%} of steps outside sim "
                        f"[{slo[j]:+.3f}, {shi[j]:+.3f}], {out_rob.mean():.0%} outside robot history "
                        f"[{rlo[j]:+.3f}, {rhi[j]:+.3f}] (worst {worst:+.3f})")
            if z > 6:
                flag(2, f"{window} {j} {NAMES[j]}: |z| {z:.1f} under the policy's normaliser")
            elif z > 3 and window == "handoff":
                flag(1, f"{window} {j} {NAMES[j]}: |z| {z:.1f}")

    if result:
        for k, lim in JUMP.items():
            v = (result.get("first_step_jump") or {}).get(k)
            if v is not None and v > lim:
                flag(2, f"first-step jump {k} {v:g} > {lim:g} (spec §9)")
        if result.get("safety_events"):
            flag(2, f"safety events {result['safety_events']}")
        if str(result.get("outcome", "")).startswith("fault"):
            flag(2, f"outcome {result['outcome']}")
        hist = np.load(DATA_DIR / "robot_dips.npz")
        peaks = np.concatenate([hist["funnel_fext_peak_n"], hist["upright_fext_peak_n"], hist["hold_fext_peak_n"]])
        p99 = np.nanpercentile(peaks, 99)
        if result.get("wrench_peak") is not None and result["wrench_peak"] > p99:
            flag(1, f"wrench peak {result['wrench_peak']:.1f} N > the campaign's contact-phase p99 {p99:.1f} N")
    return level, msgs


def _trial_dirs_from(target: Path | None) -> list[Path]:
    if target is not None:
        if (target / "policy_15hz.csv").exists() or (target / "header.json").exists():
            return [target]
        trials = sorted(p for p in target.glob("trial_*") if p.is_dir())
        if trials:
            return trials
        raise SystemExit(f"No trial_* or policy_15hz.csv found under {target}")
    link = WORKSPACE / "sessions" / "current"
    if link.exists():
        ins = link.resolve() / "insert"
        runs = sorted(p for p in ins.iterdir() if p.is_dir() and any(p.glob("trial_*"))) if ins.exists() else []
    else:
        runs = sorted(p for p in (WORKSPACE / "sessions").glob("*/insert/*_*") if p.is_dir() and any(p.glob("trial_*")))
    if not runs:
        raise SystemExit(f"No RL/contact insert runs with trial_* found under {WORKSPACE / 'sessions'}")
    latest = runs[-1]
    print(f"Inspecting latest contact-mode run: {latest}")
    return sorted(p for p in latest.glob("trial_*") if p.is_dir())


def check_one(trial: Path, cli_mode: str | None, cli_policy: Path | None, cli_norm: Path | None) -> int:
    t0 = time.perf_counter()
    result = json.loads((trial / "result.json").read_text()) if (trial / "result.json").exists() else {}
    if not (trial / "policy_15hz.csv").exists():
        outcome = result.get("outcome", "missing policy_15hz.csv")
        print(f"WARN {trial.name}: no handoff / no policy_15hz.csv (outcome={outcome})")
        return 1
    obs, shape, header, result = trial_obs(trial)
    mode = cli_mode or ("vi" if (header.get("flags") or {}).get("enable_stiffness_mod", True) else "fk")
    norm_src = cli_norm or resolve_policy_path(header, cli_policy)
    mean, std = load_norm(norm_src)
    level, msgs = check(obs, shape, mode, mean, std, result)
    verdict = ("ok", "warn", "fail")[level]
    for m in msgs:
        print(f"[{trial.name}] {m}")
    outcome = result.get("outcome", "?")
    print(f"check_rl_run [{trial.name}]: {verdict} ({shape}, {mode}, outcome={outcome}, "
          f"{len(msgs)} findings, {time.perf_counter() - t0:.1f} s)")
    return level


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", type=Path, nargs="?", help="trial_* directory or insert run directory (default: latest)")
    p.add_argument("--mode", choices=("vi", "fk"), help="default: from trial header.json enable_stiffness_mod")
    p.add_argument("--policy", type=Path, default=None, help="policy_v3 .txt file for normaliser (default: from header)")
    p.add_argument("--norm", type=Path, default=None, help="optional cached norm_*.npz instead of --policy")
    args = p.parse_args()

    trials = _trial_dirs_from(args.target.resolve() if args.target else None)
    max_level = 0
    for tr in trials:
        lv = check_one(tr, args.mode, args.policy, args.norm)
        max_level = max(max_level, lv)
    sys.exit(max_level)


if __name__ == "__main__":
    main()

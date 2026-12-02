#!/usr/bin/env python3
"""Step 0: Read-only frozen V4 JSON metrics extractor & validator.

Scans only frozen JSON files under:
    results/babyai_v4_state_component_replication_2026_11_12/{C1,C3,C4}/V4_FORMAL_{C1,C3,C4}_2026_11_12/

Asserts 0 deviation across all 21 marginal success counts, all 36 McNemar 2x2
contrast cells (C1/C3/C4 x L/H/S), 0 11-vs-R mismatches, 0 negative terminations,
and exact 720-step truncation. Writes 5 clean derived datasets into this folder.

Strict governance: Pure Python stdlib only. Never imports torch/gymnasium/minigrid.
"""

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import os
RESULTS_BASE = Path(os.environ.get(
    "V4_RESULTS_ROOT",
    ROOT / "data" / "raw" / "babyai_v4_state_component_replication_2026_11_12",
))
OUT_DIR = ROOT / "data" / "derived"

CONTROLLERS = ("C1", "C3", "C4")
ARMS = ("00", "01", "10", "11", "R", "N", "Nz")
DOOR_RE = re.compile(
    r"open the ([a-z]+) door, then open the ([a-z]+) door, then open the ([a-z]+) door"
)

# MiniGrid standard world-direction vectors: 0=East(+x), 1=South(+y), 2=West(-x), 3=North(-y)
DIR_F = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIR_R = ((0, 1), (-1, 0), (0, -1), (1, 0))


def l2_norm(vec):
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def softmax_entropy_and_margin(logits):
    vals = [float(x) for x in logits]
    mx = max(vals)
    exps = [math.exp(v - mx) for v in vals]
    z = sum(exps)
    probs = [e / z for e in exps]
    ent = -sum(p * math.log(p) for p in probs if p > 0.0)
    s = sorted(vals, reverse=True)
    margin = s[0] - s[1]
    return ent, margin


def pair_cell(treated_ok: bool, comp_ok: bool) -> str:
    if treated_ok and not comp_ok:
        return "a"
    if not treated_ok and comp_ok:
        return "b"
    if treated_ok and comp_ok:
        return "c"
    return "d"


def parse_mission_colors(mission: str):
    m = DOOR_RE.fullmatch(mission.strip())
    if not m:
        raise ValueError(f"Unexpected mission string: {mission!r}")
    c1, c2, c3 = m.groups()
    return f"{c1}>{c2}>{c3}", c1


def reconstruct_room_and_path(receipt_11):
    """Reconstruct exact 2D room grid and prefix path strictly from 7x7x3 observations."""
    tr = receipt_11["trace"]
    ostep = int(receipt_11["opportunity_step"])
    ax, ay = 0, 0
    grid = {}
    path = []
    for i in range(ostep + 1):
        s = tr[i]
        obs = s["matched_prefix"]["pre_action_input"]["observation"]
        adir = int(obs["direction"])
        img = obs["image"]
        act = int(s["executed_action"])
        path.append({
            "step": i,
            "ax": ax,
            "ay": ay,
            "dir": adir,
            "executed_action": act,
            "stage_before": int(s["stage_before"]),
            "writes_before": int(s["writes_before"]),
            "ledger_advanced": bool(s["ledger_advanced"]),
        })
        fx, fy = DIR_F[adir]
        rx, ry = DIR_R[adir]
        for ex in range(7):
            for ey in range(7):
                cell = tuple(int(v) for v in img[ex][ey])
                if cell[0] != 0:
                    wx = ax + (ex - 3) * rx + (6 - ey) * fx
                    wy = ay + (ex - 3) * ry + (6 - ey) * fy
                    grid[(wx, wy)] = cell
        if act == 2:
            ax, ay = ax + fx, ay + fy

    xs = [k[0] for k in grid]
    ys = [k[1] for k in grid]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    norm_path = [
        {
            "step": p["step"],
            "x": p["ax"] - minx,
            "y": p["ay"] - miny,
            "dir": p["dir"],
            "executed_action": p["executed_action"],
            "stage_before": p["stage_before"],
            "writes_before": p["writes_before"],
            "ledger_advanced": p["ledger_advanced"],
        }
        for p in path
    ]
    doors = [
        {"x": k[0] - minx, "y": k[1] - miny, "type_id": v[0], "color_id": v[1], "state_id": v[2]}
        for k, v in sorted(grid.items())
        if v[0] == 4
    ]
    cells = [
        {"x": wx - minx, "y": wy - miny, "cell": list(grid.get((wx, wy), (0, 0, 0)))}
        for wy in range(miny, maxy + 1)
        for wx in range(minx, maxx + 1)
    ]
    return {
        "width": maxx - minx + 1,
        "height": maxy - miny + 1,
        "doors": doors,
        "cells": cells,
        "prefix_path": norm_path,
    }


def main():
    episodes_rows = []
    diag_rows = []
    mission_ctr_stats = defaultdict(lambda: {
        "n_opp": 0,
        **{f"arm{a}_succ": 0 for a in ARMS},
    })
    mission_all_stats = defaultdict(lambda: {
        "n_opp": 0,
        **{f"arm{a}_succ": 0 for a in ARMS},
    })
    first_color_stats = defaultdict(lambda: {
        "n_opp": 0,
        **{f"arm{a}_succ": 0 for a in ARMS},
    })

    case_640042 = None
    c3_h_b_candidates = []
    c3_h_b_summary = []

    for ctr in CONTROLLERS:
        run_dir = RESULTS_BASE / ctr / f"V4_FORMAL_{ctr}_2026_11_12"
        summary_path = run_dir / "RECALCULATED_SUMMARY.json"
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)

        opp_dir = run_dir / "opportunities"
        files = sorted(opp_dir.glob("*.json"))
        if len(files) != 1000:
            print(f"ERROR: Expected 1000 opportunity files for {ctr}, found {len(files)}", file=sys.stderr)
            sys.exit(1)

        succ_counts = {a: 0 for a in ARMS}
        contrast_counts = {
            "L": {"a": 0, "b": 0, "common_success": 0, "common_failure": 0},
            "H": {"a": 0, "b": 0, "common_success": 0, "common_failure": 0},
            "S": {"a": 0, "b": 0, "common_success": 0, "common_failure": 0},
        }
        r_mismatches = 0
        ctr_diag_rows = []

        for fpath in files:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            opp_id = str(data["opportunity_id"])
            receipts = {r["arm"]: r for r in data["receipts"]}
            if set(receipts.keys()) != set(ARMS):
                print(f"ERROR: Missing arms in {fpath}: {set(receipts.keys())}", file=sys.stderr)
                sys.exit(1)

            r_ref = receipts["11"]
            seed = int(r_ref["seed"])
            ostep = int(r_ref["opportunity_step"])
            mission = str(r_ref["mission"])
            door_order, first_color = parse_mission_colors(mission)

            # Check 11 == R
            if bool(receipts["11"]["success"]) != bool(receipts["R"]["success"]) or int(receipts["11"]["steps"]) != int(receipts["R"]["steps"]):
                r_mismatches += 1

            # Per-arm extraction and assertions
            for arm in ARMS:
                r = receipts[arm]
                steps = int(r["steps"])
                reward = float(r["reward"])
                terminated = bool(r["terminated"])
                truncated = bool(r["truncated"])
                success = bool(r["success"])
                reason = str(r["termination_reason"])

                if terminated and reward <= 0.0:
                    print(f"ERROR: Negative/zero reward termination in {ctr} {opp_id} arm {arm}", file=sys.stderr)
                    sys.exit(1)
                if truncated and steps != 720:
                    print(f"ERROR: Truncated episode with steps={steps} != 720 in {ctr} {opp_id} arm {arm}", file=sys.stderr)
                    sys.exit(1)
                if success:
                    succ_counts[arm] += 1

                episodes_rows.append({
                    "controller": ctr,
                    "opportunity_id": opp_id,
                    "seed": seed,
                    "opportunity_step": ostep,
                    "mission": mission,
                    "door_order": door_order,
                    "arm": arm,
                    "steps": steps,
                    "reward": reward,
                    "terminated": int(terminated),
                    "truncated": int(truncated),
                    "success": int(success),
                    "termination_reason": reason,
                })

            # Contrasts
            s11 = bool(receipts["11"]["success"])
            s01 = bool(receipts["01"]["success"])
            s10 = bool(receipts["10"]["success"])
            sNz = bool(receipts["Nz"]["success"])
            sN = bool(receipts["N"]["success"])

            l_cell = pair_cell(s11, s01)
            h_cell = pair_cell(s11, s10)
            s_cell = pair_cell(sNz, sN)

            for cname, cell in (("L", l_cell), ("H", h_cell), ("S", s_cell)):
                if cell == "a":
                    contrast_counts[cname]["a"] += 1
                elif cell == "b":
                    contrast_counts[cname]["b"] += 1
                elif cell == "c":
                    contrast_counts[cname]["common_success"] += 1
                else:
                    contrast_counts[cname]["common_failure"] += 1

            # Event-step internal state & policy diagnostics from matched_prefix on arm 11
            ev_step = receipts["11"]["trace"][ostep]
            mp = ev_step["matched_prefix"]
            fo = mp["forward_output"]
            nav_h = fo["navigation_hidden_after_forward"][0]
            task_h = fo["task_hidden_after_forward"][0]
            logits = fo["logits"]
            ent, margin = softmax_entropy_and_margin(logits)

            step1_10 = int(receipts["10"]["trace"][ostep + 1]["executed_action"])
            step1_11 = int(receipts["11"]["trace"][ostep + 1]["executed_action"])

            drow = {
                "controller": ctr,
                "opportunity_id": opp_id,
                "seed": seed,
                "opportunity_step": ostep,
                "tertile": "",
                "mission": mission,
                "door_order": door_order,
                "first_door_color": first_color,
                "stage_before": int(ev_step["stage_before"]),
                "writes_before": int(ev_step["writes_before"]),
                "norm_nav_hidden_after_fwd": round(l2_norm(nav_h), 6),
                "norm_task_hidden_after_fwd": round(l2_norm(task_h), 6),
                "policy_entropy": round(ent, 6),
                "policy_logit_margin": round(margin, 6),
                "proposed_action_at_event": int(fo["proposed_action"]),
                "arm10_step1_action": step1_10,
                "arm11_step1_action": step1_11,
                "step1_action_diverged_11_vs_10": int(step1_10 != step1_11),
                "L_cell": l_cell,
                "H_cell": h_cell,
                "S_cell": s_cell,
            }
            ctr_diag_rows.append(drow)

            # Aggregations for Fig S2a
            for bucket in (
                mission_ctr_stats[(ctr, door_order)],
                mission_all_stats[door_order],
                first_color_stats[(ctr, first_color)],
            ):
                bucket["n_opp"] += 1
                for arm in ARMS:
                    if receipts[arm]["success"]:
                        bucket[f"arm{arm}_succ"] += 1

            # Case study 640042:22 (C1)
            if ctr == "C1" and opp_id == "640042:22":
                room = reconstruct_room_and_path(receipts["11"])
                ev_pre_img = mp["pre_action_input"]["observation"]["image"]
                ev_post_img = mp["post_step_observation"]["image"]
                case_640042 = {
                    "controller": "C1",
                    "opportunity_id": opp_id,
                    "seed": seed,
                    "opportunity_step": ostep,
                    "mission": mission,
                    "door_order": door_order,
                    "stage_before": int(ev_step["stage_before"]),
                    "writes_before": int(ev_step["writes_before"]),
                    "room_reconstruction": room,
                    "event_pre_action_7x7_image": ev_pre_img,
                    "event_post_step_7x7_image": ev_post_img,
                    "event_direction": int(mp["pre_action_input"]["observation"]["direction"]),
                    "event_logits": [round(float(v), 6) for v in logits],
                    "proposed_action_at_event": int(fo["proposed_action"]),
                    "norm_nav_hidden_after_fwd": round(l2_norm(nav_h), 6),
                    "norm_task_hidden_after_fwd": round(l2_norm(task_h), 6),
                    "nav_hidden_sample_16": [round(float(v), 4) for v in nav_h[:16]],
                    "task_hidden_sample_16": [round(float(v), 4) for v in task_h[:16]],
                    "arms": {
                        arm: {
                            "steps": int(receipts[arm]["steps"]),
                            "success": bool(receipts[arm]["success"]),
                            "truncated": bool(receipts[arm]["truncated"]),
                            "reward": float(receipts[arm]["reward"]),
                            "event_and_post_actions": [
                                int(s["executed_action"])
                                for s in receipts[arm]["trace"][ostep : min(len(receipts[arm]["trace"]), ostep + 16)]
                            ],
                        }
                        for arm in ARMS
                    },
                }

            # Case study C3 H_cell == "b" (arm 10 succeeded, arm 11 truncated)
            if ctr == "C3" and h_cell == "b":
                c3_h_b_summary.append({
                    "seed": seed,
                    "opportunity_step": ostep,
                    "arm10_steps": int(receipts["10"]["steps"]),
                    "arm11_steps": int(receipts["11"]["steps"]),
                    "step1_diverged": int(step1_10 != step1_11),
                })
                c3_h_b_candidates.append((int(receipts["10"]["steps"]), opp_id, data))

        # Assign strictly disjoint within-controller integer opportunity_step tertiles (q33, q67)
        steps_sorted = sorted(r["opportunity_step"] for r in ctr_diag_rows)
        n_c = len(steps_sorted)
        q33 = steps_sorted[int(round((n_c - 1) * (1.0 / 3.0)))]
        q67 = steps_sorted[int(round((n_c - 1) * (2.0 / 3.0)))]
        for r in ctr_diag_rows:
            st = r["opportunity_step"]
            if st <= q33:
                r["tertile"] = "Early"
            elif st <= q67:
                r["tertile"] = "Mid"
            else:
                r["tertile"] = "Late"
        ctr_diag_rows.sort(key=lambda r: (r["opportunity_step"], r["seed"]))
        diag_rows.extend(ctr_diag_rows)

        # Assertions against RECALCULATED_SUMMARY.json
        if r_mismatches != 0:
            print(f"ERROR: 11!=R mismatches in {ctr}: {r_mismatches}", file=sys.stderr)
            sys.exit(1)
        for arm in ARMS:
            expected = int(summary["success_counts"][arm])
            if succ_counts[arm] != expected:
                print(f"ERROR: {ctr} arm {arm} success={succ_counts[arm]} != expected {expected}", file=sys.stderr)
                sys.exit(1)
        for cname in ("L", "H", "S"):
            for key in ("a", "b", "common_success", "common_failure"):
                expected = int(summary["contrasts"][cname][key])
                got = contrast_counts[cname][key]
                if got != expected:
                    print(f"ERROR: {ctr} contrast {cname}.{key}={got} != expected {expected}", file=sys.stderr)
                    sys.exit(1)
        print(f"[PASS] {ctr}: 1000 files, 7000 episodes, 7 arm counts & 12 McNemar cells exact match, 0 11!=R mismatches.")

    if case_640042 is None:
        print("ERROR: Failed to extract C1 640042:22", file=sys.stderr)
        sys.exit(1)
    if len(c3_h_b_candidates) != 48:
        print(f"ERROR: Expected 48 C3 H_cell=b cases, got {len(c3_h_b_candidates)}", file=sys.stderr)
        sys.exit(1)

    c3_h_b_candidates.sort(key=lambda t: (t[0], t[1]))
    _, best_id, best_data = c3_h_b_candidates[0]
    brs = {r["arm"]: r for r in best_data["receipts"]}
    bostep = int(brs["10"]["opportunity_step"])
    bev = brs["10"]["trace"][bostep]
    bfo = bev["matched_prefix"]["forward_output"]
    case_c3_H = {
        "controller": "C3",
        "selected_opportunity_id": best_id,
        "seed": int(brs["10"]["seed"]),
        "opportunity_step": bostep,
        "mission": str(brs["10"]["mission"]),
        "door_order": parse_mission_colors(str(brs["10"]["mission"]))[0],
        "stage_before": int(bev["stage_before"]),
        "writes_before": int(bev["writes_before"]),
        "event_logits": [round(float(v), 6) for v in bfo["logits"]],
        "proposed_action_at_event": int(bfo["proposed_action"]),
        "norm_nav_hidden_after_fwd": round(l2_norm(bfo["navigation_hidden_after_forward"][0]), 6),
        "norm_task_hidden_after_fwd": round(l2_norm(bfo["task_hidden_after_forward"][0]), 6),
        "arms": {
            arm: {
                "steps": int(brs[arm]["steps"]),
                "success": bool(brs[arm]["success"]),
                "truncated": bool(brs[arm]["truncated"]),
                "reward": float(brs[arm]["reward"]),
                "event_and_post_actions": [
                    int(s["executed_action"])
                    for s in brs[arm]["trace"][bostep : min(len(brs[arm]["trace"]), bostep + 18)]
                ],
                "post_event_actions_full_if_short": (
                    [int(s["executed_action"]) for s in brs[arm]["trace"][bostep:]]
                    if len(brs[arm]["trace"]) <= 60
                    else [int(s["executed_action"]) for s in brs[arm]["trace"][bostep : bostep + 30]]
                ),
            }
            for arm in ARMS
        },
        "all_48_c3_H_discordant_b_stats": {
            "count": len(c3_h_b_summary),
            "step1_diverged_count": sum(x["step1_diverged"] for x in c3_h_b_summary),
            "arm10_steps_min": min(x["arm10_steps"] for x in c3_h_b_summary),
            "arm10_steps_max": max(x["arm10_steps"] for x in c3_h_b_summary),
        },
    }

    # Write 5 frozen output files
    ep_cols = [
        "controller", "opportunity_id", "seed", "opportunity_step", "mission",
        "door_order", "arm", "steps", "reward", "terminated", "truncated",
        "success", "termination_reason",
    ]
    with open(OUT_DIR / "all_21k_episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ep_cols)
        w.writeheader()
        w.writerows(episodes_rows)

    diag_cols = [
        "controller", "opportunity_id", "seed", "opportunity_step", "tertile",
        "mission", "door_order", "first_door_color", "stage_before", "writes_before",
        "norm_nav_hidden_after_fwd", "norm_task_hidden_after_fwd", "policy_entropy",
        "policy_logit_margin", "proposed_action_at_event", "arm10_step1_action",
        "arm11_step1_action", "step1_action_diverged_11_vs_10", "L_cell", "H_cell", "S_cell",
    ]
    with open(OUT_DIR / "opportunity_diagnostics_3k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=diag_cols)
        w.writeheader()
        w.writerows(diag_rows)

    with open(OUT_DIR / "case_study_640042_22.json", "w", encoding="utf-8") as f:
        json.dump(case_640042, f, indent=2)

    with open(OUT_DIR / "case_study_c3_H_discordant.json", "w", encoding="utf-8") as f:
        json.dump(case_c3_H, f, indent=2)

    m_rows = []
    for (ctr, door_order), st in sorted(mission_ctr_stats.items()):
        m_rows.append({
            "scope": "per_controller_permutation",
            "controller": ctr,
            "group_key": door_order,
            "first_door_color": door_order.split(">")[0],
            **st,
        })
    for door_order, st in sorted(mission_all_stats.items()):
        m_rows.append({
            "scope": "combined_permutation",
            "controller": "ALL_3_CONTROLLERS",
            "group_key": door_order,
            "first_door_color": door_order.split(">")[0],
            **st,
        })
    for (ctr, fcol), st in sorted(first_color_stats.items()):
        m_rows.append({
            "scope": "per_controller_first_color",
            "controller": ctr,
            "group_key": fcol,
            "first_door_color": fcol,
            **st,
        })
    m_cols = [
        "scope", "controller", "group_key", "first_door_color", "n_opp",
        "arm00_succ", "arm01_succ", "arm10_succ", "arm11_succ", "armR_succ",
        "armN_succ", "armNz_succ",
    ]
    with open(OUT_DIR / "mission_120_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=m_cols)
        w.writeheader()
        w.writerows(m_rows)

    print(f"Wrote 5 datasets to {OUT_DIR}:")
    print(f" - all_21k_episodes.csv ({len(episodes_rows)} rows)")
    print(f" - opportunity_diagnostics_3k.csv ({len(diag_rows)} rows)")
    print(f" - case_study_640042_22.json (seed={case_640042['seed']}, step={case_640042['opportunity_step']})")
    print(f" - case_study_c3_H_discordant.json (seed={case_c3_H['seed']}, step={case_c3_H['opportunity_step']}, 48 H=b cases)")
    print(f" - mission_120_summary.csv ({len(m_rows)} rows; unique permutations={len(mission_all_stats)})")


if __name__ == "__main__":
    main()

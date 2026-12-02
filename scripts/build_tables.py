#!/usr/bin/env python3
"""Build the journal-clean Online Resource Tables S2-S3 in phase3b_v2_assets/tables.

Table 1 and Table S1 are frozen Gate-2 assets. Their builders are kept below for
provenance but are not run by default; pass --include-frozen-main-tables only
with explicit authorization to rebuild them.
"""

import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import os
RESULTS = Path(os.environ.get(
    "V4_RESULTS_ROOT",
    ROOT / "data" / "raw" / "babyai_v4_state_component_replication_2026_11_12",
))
OUT_DIR = ROOT / "figures" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DERIVED = ROOT / "data" / "derived"

TITLE_FILL = "1F3864"
HEADER_FILL = "D9E2F3"
ALT_FILL = "F2F6FB"
NA_FILL = "F3F4F6"
BORDER_COLOR = "BFBFBF"
FONT_NAME = "Arial"

THIN = Side(style="thin", color=BORDER_COLOR)
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def rich(text, sub=None, italic=False, bold=True, size=9):
    runs = [TextBlock(InlineFont(rFont=FONT_NAME, sz=size, b=bold, i=italic), text)]
    if sub:
        runs.append(TextBlock(
            InlineFont(rFont=FONT_NAME, sz=size, b=bold, i=italic,
                       vertAlign="subscript"), sub))
    return CellRichText(runs)


def tex(value):
    s = str(value)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    s = s.replace("_", r"\_\allowbreak{}")
    s = (s.replace("≥", r"$\ge$").replace("≤", r"$\le$")
          .replace("α", r"$\alpha$").replace("Δ", r"$\Delta$")
          .replace("×", r"$\times$").replace("−", r"$-$")
          .replace("→", r"$\to$").replace("–", "--")
          .replace("~", r"\textasciitilde{}")
          .replace("§", r"\S").replace("‘", "'").replace("’", "'"))
    return s


def tex_row(cells):
    return " & ".join(tex(c) for c in cells) + r" \\"


def tex_row_raw(cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def load_summary(ctr):
    p = (RESULTS / ctr / f"V4_FORMAL_{ctr}_2026_11_12" / "RECALCULATED_SUMMARY.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt_p(p):
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.5g}"


def new_sheet(wb, name, title, subtitle, ncols):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    c = ws.cell(1, 1, title)
    c.font = Font(name=FONT_NAME, size=13, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=TITLE_FILL)
    c.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 24

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    c = ws.cell(2, 1, subtitle)
    c.font = Font(name=FONT_NAME, size=9, italic=True, color="4B5563")
    c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    ws.row_dimensions[2].height = 34
    return ws


def write_header(ws, row, headers, widths):
    for j, (h, w) in enumerate(zip(headers, widths), start=1):
        c = ws.cell(row, j, h)
        c.font = Font(name=FONT_NAME, size=9, bold=True, color="1F2937")
        c.fill = PatternFill("solid", fgColor=HEADER_FILL)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[row].height = 34


def write_row(ws, row, values, formats, fill=None, bold=False):
    for j, (v, fmt) in enumerate(zip(values, formats), start=1):
        c = ws.cell(row, j, v)
        c.font = Font(name=FONT_NAME, size=9, bold=bold, color="1F2937")
        c.border = BORDER
        c.alignment = Alignment(
            horizontal="left" if isinstance(v, str) else "right",
            vertical="center", wrap_text=isinstance(v, str))
        if fmt:
            c.number_format = fmt
        if fill:
            c.fill = PatternFill("solid", fgColor=fill)


def write_notes(ws, start_row, notes, ncols, height=26):
    r = start_row
    for note in notes:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
        c = ws.cell(r, 1, note)
        c.font = Font(name=FONT_NAME, size=8, italic=True, color="4B5563")
        c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        ws.row_dimensions[r].height = height
        r += 1


def page_setup(ws):
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def table1():
    header = ["Controller", "Status", "Contrast", "Arms",
              rich("n", "paired"), "a", "b", "c", "d",
              "Estimate (pp)", "CP lower (pp)", "CP upper (pp)",
              CellRichText([
                  TextBlock(InlineFont(rFont=FONT_NAME, sz=9, b=True), "McNemar "),
                  TextBlock(InlineFont(rFont=FONT_NAME, sz=9, b=True, i=True), "p")]),
              "Frozen category"]

    widths = [10, 25, 12, 10, 9, 6, 6, 6, 6, 11, 13, 13, 13, 30]
    formats = [None, None, None, None, "#,##0", "0", "0", "0", "0",
               "+0.0;-0.0;0.0", "+0.0000;-0.0000;0.0000",
               "+0.0000;-0.0000;0.0000", "[<0.001]0.00E+00;0.0000", None]

    rows = []
    for ctr in ("C1", "C3", "C4"):
        s = load_summary(ctr)
        for key, label, arms in (("L", "L (11 vs 01)", "11 vs 01"),
                                 ("H", "H (11 vs 10)", "11 vs 10"),
                                 ("S", "S (Nz vs N)", "Nz vs N")):
            con = s["contrasts"][key]
            rows.append([
                ctr, "VALID_RUN", label, arms, 1000,
                con["a"], con["b"], con["common_success"], con["common_failure"],
                round(con["estimate"] * 100, 1),
                round(con["interval"]["lower"] * 100, 4),
                round(con["interval"]["upper"] * 100, 4),
                con["mcnemar_exact_two_sided_p"],
                con["category"],
            ])
    rows.append(["C2", "INCOMPLETE / STOP_BUDGET_ESTIMATE", "L / H / S", "—",
                 "428/1,000", "NA", "NA", "NA", "NA", "NA", "NA", "NA", "NA",
                 "NA (Incomplete; not zero)"])
    rows.append(["C0", "NOT_RUN / INCOMPLETE; effect UNKNOWN", "L / H / S", "—",
                 "0 eligible (2,122 seeds)", "NA", "NA", "NA", "NA", "NA", "NA",
                 "NA", "NA", "NA (0 eligible; not zero)"])

    wb = Workbook()
    wb.remove(wb.active)
    ws = new_sheet(wb, "Table 1",
                   "Table 1 | Five-controller quantitative ledger and stopping boundaries",
                   "Paired Clopper–Pearson difference bounds are one-sided with α = 0.05/26. "
                   "a = treated-only win, b = comparator-only win, c = both succeed, d = both fail. "
                   "C1/C3/C4 each use 1,000 paired opportunities. NA is not zero.",
                   14)
    write_header(ws, 4, header, widths)
    for i, row in enumerate(rows, start=5):
        fill = NA_FILL if row[0] in ("C2", "C0") else (ALT_FILL if i % 2 == 0 else None)
        write_row(ws, i, row, formats, fill=fill)
    write_notes(ws, 5 + len(rows) + 1, [
        "C1/C3/C4: 1,000/1,000 paired opportunities and 7,000/7,000 episodes each; all seven arms complete; 11 = R matched per opportunity; technical, reference-health (≥750/1,000) and fault-damage (Δ joint ≥ 0.10) gates passed.",
        "C2: stopped at 428/1,000 paired opportunities (2,996 episodes; 1,699,209 transitions; 5,877.125 s; predicted 18,327.09 s > 18,000 s) under STOP_BUDGET_ESTIMATE; no final receipt; formal H/L/S not computed.",
        "C0: 2,122 seeds and 75,350 transitions scanned with 0 eligible opportunities; predicted ~13.2 ks > 10,800 s; effect UNKNOWN; no final receipt; not a scientific zero.",
        "p is the exact two-sided McNemar p; shown with three significant digits in scientific notation when p < 0.001, otherwise up to five significant digits. Values are rounded for display; the frozen JSON carries full precision.",
    ], 14)

    page_setup(ws)
    wb.save(OUT_DIR / "Table1_five_controllers.xlsx")

    lines = [
        r"% Requires \usepackage{booktabs,graphicx,array}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Five-controller quantitative ledger and stopping boundaries.}",
        r"\label{tab:five-controllers}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{2.65cm} l >{\raggedright\arraybackslash}p{1.2cm} r r r r r r r r l >{\raggedright\arraybackslash}p{3.2cm}@{}}",
        r"\toprule",
        tex_row_raw(["Controller", "Status", "Contrast", "Arms",
                     r"$n_{\mathrm{paired}}$", "a", "b", "c", "d",
                     "Estimate (pp)", "CP lower (pp)", "CP upper (pp)",
                     r"McNemar $p$", "Frozen category"]),
        r"\midrule",
    ]
    for row in rows[:9]:
        tex_row_values = (
            row[:4] + [f"{row[4]:,}"] + row[5:9]
            + [f"{row[9]:+.1f}", f"{row[10]:+.4f}", f"{row[11]:+.4f}"]
            + [fmt_p(row[12]), row[13]])
        lines.append(tex_row(tex_row_values))
    lines += [
        r"\midrule",
        r"C2 & INCOMPLETE / STOP\_\allowbreak{}BUDGET\_\allowbreak{}ESTIMATE & L/H/S & -- & 428/1,000 & \multicolumn{9}{c}{NA (Incomplete; not zero)} \\",
        r"C0 & NOT\_\allowbreak{}RUN / INCOMPLETE; effect UNKNOWN & L/H/S & -- & 0 eligible (2,122 seeds) & \multicolumn{9}{c}{NA (0 eligible; not zero)} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\parbox{\textwidth}{\scriptsize \textit{Notes.} Pairwise differences use frozen paired Clopper--Pearson bounds (one-sided $\alpha = 0.05/26$). a: treated-only win; b: comparator-only win; c: both succeed; d: both fail. C1/C3/C4 each use 1,000 paired opportunities and pass the reference-health ($\ge 750/1{,}000$) and fault-damage ($\Delta_{\mathrm{joint}} \ge 0.10$) gates; 11=R has 0 mismatches. C2 stopped at 428/1,000 under STOP\_BUDGET\_ESTIMATE; C0 scanned 2,122 seeds with 0 eligible opportunities. NA is not zero; C2/C0 are excluded from the replicated set. The $p$ values are exact two-sided McNemar tests; values below 0.001 are shown in scientific notation.}",
        r"\end{table*}",
    ]
    (OUT_DIR / "Table1_five_controllers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_s1():
    headers = ["Controller", "Arm 00", "Arm 01", "Arm 10", "Arm 11",
               "Arm R", "Arm N", "Arm Nz",
               CellRichText([
                   TextBlock(InlineFont(rFont=FONT_NAME, sz=9, b=True), "Δ"),
                   TextBlock(InlineFont(rFont=FONT_NAME, sz=9, b=True,
                                        vertAlign="subscript"), "joint")]),
               "11=R mismatches", "Ref health (successes / 750)",
               "Damage (Δ joint)", "All gates"]
    widths = [10, 8, 8, 8, 8, 8, 8, 8, 12, 12, 16, 12, 10]
    formats = [None, "0", "0", "0", "0", "0", "0", "0", "0.000", "0", None, "0.000", None]

    rows = []
    for ctr in ("C1", "C3", "C4"):
        s = load_summary(ctr)
        sc = s["success_counts"]
        gates = s["gates"]
        rows.append([
            ctr, sc["00"], sc["01"], sc["10"], sc["11"], sc["R"], sc["N"], sc["Nz"],
            gates["fault_damage"]["delta_joint"],
            gates["joint_reference"]["mismatches"],
            f"{gates['reference_health']['successes']} / 750",
            gates["fault_damage"]["delta_joint"],
            "PASS",
        ])

    wb = Workbook()
    wb.remove(wb.active)
    ws = new_sheet(wb, "Table S1",
                   "Table S1 | Seven-arm marginal success counts and gate details",
                   "Each arm denominator is 1,000 episodes. 11=R is checked per paired opportunity; "
                   "reference-health gate ≥750/1,000; damage gate Δ joint ≥ 0.10. "
                   "Arm IDs are text to preserve leading zeros.",
                   13)
    write_header(ws, 4, headers, widths)
    for i, row in enumerate(rows, start=5):
        write_row(ws, i, row, formats, fill=ALT_FILL if i % 2 == 0 else None)
    write_notes(ws, 5 + len(rows) + 1, [
        "C1/C3/C4 each contribute 1,000 paired opportunities and 7,000 episodes. All seven arms are present; the joint reference R matches arm 11 per opportunity (0 mismatches).",
        "Reference-health gate: at least 750/1,000 reference successes. Damage gate: Δ joint = R − 00 at least 0.10. All three valid controllers pass every gate.",
        "C2 (428/1,000, STOP_BUDGET_ESTIMATE) and C0 (0 eligible, 2,122 seeds) have no completed seven-arm roster; their cells are NA in Table 1 and are not zero.",
    ], 13)

    page_setup(ws)
    wb.save(OUT_DIR / "TableS1_seven_arms_and_gates.xlsx")

    lines = [
        r"% Requires \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Online Resource Table S1: seven-arm marginal success counts and gate details for the three valid controllers.}",
        r"\label{tab:seven-arms}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r r r l r l@{}}",
        r"\toprule",
        tex_row_raw(["Controller", "Arm 00", "Arm 01", "Arm 10", "Arm 11",
                     "Arm R", "Arm N", "Arm Nz", r"$\Delta_{\mathrm{joint}}$",
                     "11=R mismatches", "Ref health (successes / 750)",
                     r"Damage ($\Delta_{\mathrm{joint}}$)", "All gates"]),
        r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(row))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\parbox{\textwidth}{\scriptsize \textit{Notes.} Each arm denominator is 1,000 episodes. The 11=R check is per paired opportunity (0 mismatches in all three controllers). Reference health requires at least 750/1,000 reference successes; the damage gate requires $\Delta_{\mathrm{joint}} \ge 0.10$. C2 and C0 have no completed seven-arm roster; their cells are NA in Table 1 and are not zero.}",
        r"\end{table*}",
    ]
    (OUT_DIR / "TableS1_seven_arms_and_gates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_s2():
    part_a_headers = ["Component", "Specification"]
    part_a_widths = [24, 92]
    part_a_rows = [
        ["Policy / schema",
         "semantic_bound (explicit_target_binding_checkpoint_v5); parameter count 365,944"],
        ["Observation & carrier",
         "ThreeStageOpenDoors (num_doors = 4, max_steps = 720, 7×7×3 egocentric grid, 4 directions, 7 discrete actions)"],
        ["Visual encoder",
         "Embedding dims object = 8, color = 4, state = 4 + 2 target-binding channels (cell_dim = 18) → "
         "2 × Conv2d(32, 3×3, pad = 1, ReLU) → Linear(128)"],
        ["Mission & target encoders",
         "Mission Embedding(16) + GRU(16); active target color Embedding(16) (NO_TARGET = 6)"],
        ["Dual recurrent states",
         "Navigation GRUCell(140 → 128) (N*, direction embedding 4, previous-action embedding 8); "
         "Task GRUCell(160 → 64) (T*, masked reset per step)"],
        ["Policy head & binding bias",
         "Linear(192 → 7) + learnable softplus Toggle bias (init = 4.0) applied to action = 5 "
         "on a closed matching target door"],
        ["Optimization & training recipe",
         "AdamW, batch_size = 16, weight_decay = 1e-5, gradient_clip = 1.0; "
         "Phase 1 expert pretraining (50 epochs, 800 expert trajectories, lr = 3e-4); "
         "Phase 2 anchored fine-tuning (12 epochs, 800 expert + 40 recovery trajectories, lr = 1e-4)"],
        ["Runtime stack",
         "CUDA GPU, PyTorch 2.5.1+cu121, Gymnasium 1.4.0, MiniGrid 3.1.0"],
    ]

    part_b_headers = ["Controller", "Train seed", "Train time (s)", "Eval seed block",
                      "Wall cap (s)", "Scanned seeds", "Transitions",
                      "Paired opportunities", "Status"]
    part_b_widths = [10, 11, 12, 16, 11, 18, 13, 22, 34]
    part_b_formats = [None, "#,##0", "0.0", None, "#,##0", "#,##0", "#,##0", None, None]
    part_b_rows = [
        ["C0", 260716, 143.4, "620000–639999", 10800, 2122, 75350,
         "0 eligible", "NOT_RUN / INCOMPLETE (effect UNKNOWN)"],
        ["C1", 270001, 288.5, "640000–659999", 18000, 12325, 2440911,
         "1,000 (7,000 ep.)", "VALID_RUN (all gates PASS)"],
        ["C2", 270011, 283.3, "660000–679999", 18000, "Stopped (seed 663315)", 1699209,
         "428 / 1,000 (2,996 ep.)", "INCOMPLETE / STOP_BUDGET_ESTIMATE"],
        ["C3", 270021, 294.5, "680000–699999", 18000, 15469, 2894423,
         "1,000 (7,000 ep.)", "VALID_RUN (all gates PASS)"],
        ["C4", 270031, 295.5, "720000–739999", 18000, 11292, 3052727,
         "1,000 (7,000 ep.)", "VALID_RUN (all gates PASS)"],
    ]

    wb = Workbook()
    wb.remove(wb.active)

    ws1 = new_sheet(
        wb, "Part A architecture",
        "Online Resource Table S2 (Part A) | Dual-state policy architecture and two-stage training recipe",
        "All fields are read from experiments/semantic_subgoal_memory_v5/{model.py, contracts.py, pipeline.py} "
        "and the frozen RUN_METADATA.json checkpoint configuration. No values are estimated.",
        2,
    )
    write_header(ws1, 4, part_a_headers, part_a_widths)
    for i, row in enumerate(part_a_rows, start=5):
        write_row(ws1, i, row, [None, None], fill=ALT_FILL if i % 2 == 0 else None)
        ws1.row_dimensions[i].height = 44
    write_notes(ws1, 5 + len(part_a_rows) + 1, [
        "The checkpoint schema is explicit_target_binding_checkpoint_v5 with policy semantic_bound; the parameter count is 365,944.",
        "N* and T* denote the navigation and task recurrent states. The learnable binding bias is applied to action = 5 (Toggle) on a closed matching target door.",
        "Phase 1 uses 800 expert trajectories for 50 epochs at lr = 3e-4; Phase 2 alternates 800 expert and 40 recovery trajectories for 12 epochs at lr = 1e-4.",
    ], 2, height=30)
    page_setup(ws1)

    ws2 = new_sheet(
        wb, "Part B cohort",
        "Online Resource Table S2 (Part B) | Five-controller cohort seeds, budgets, and evaluation summary",
        "Read from the five formal RUN_METADATA.json files, the three FINAL_RECEIPT.json files, the C2 stop "
        "completion receipt, and the C0 resource feasibility stop record. C0 and C2 are incomplete, not zero.",
        9,
    )
    write_header(ws2, 4, part_b_headers, part_b_widths)
    for i, row in enumerate(part_b_rows, start=5):
        write_row(ws2, i, row, part_b_formats,
                  fill=NA_FILL if row[0] in ("C0", "C2") else (ALT_FILL if i % 2 == 0 else None))
        ws2.row_dimensions[i].height = 32
    write_notes(ws2, 5 + len(part_b_rows) + 1, [
        "C0 uses an independently trained baseline checkpoint (seed 260716) built with the same recipe, plans only the N/Nz comparison, and could not generate eligible paired opportunities under single-process throughput degradation; its scientific effect is UNKNOWN.",
        "All five controller weights are independently trained, and the evaluation seed blocks are strictly disjoint.",
        "C1/C3/C4 completed 1,000 paired opportunities (7,000 episodes each) and passed all gates. C2 stopped at 428/1,000 under STOP_BUDGET_ESTIMATE. Values are not zero.",
    ], 9, height=30)
    page_setup(ws2)

    wb.save(OUT_DIR / "TableS2_architecture_and_protocol.xlsx")

    lines = [
        r"% Requires \usepackage{booktabs,graphicx,array}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Online Resource Table S2: controller architecture, training hyperparameters, and cohort protocol configuration.}",
        r"\label{tab:architecture-protocol}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\textbf{Part A. Dual-state policy architecture and two-stage training recipe}\\[2pt]",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.4cm} >{\raggedright\arraybackslash}p{13.1cm}@{}}",
        r"\toprule",
        tex_row_raw(["Component", "Specification"]),
        r"\midrule",
    ]
    for row in part_a_rows:
        lines.append(tex_row(row))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{8pt}",
        r"\textbf{Part B. Five-controller cohort seeds, budgets, and evaluation summary}\\[2pt]",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l r r l r l r l >{\raggedright\arraybackslash}p{3.6cm}@{}}",
        r"\toprule",
        tex_row_raw(part_b_headers),
        r"\midrule",
    ]
    for row in part_b_rows:
        fmt_int = lambda v: f"{v:,}" if isinstance(v, int) else str(v)
        lines.append(tex_row([
            row[0], str(row[1]), f"{row[2]:.1f}", row[3],
            fmt_int(row[4]), fmt_int(row[5]), fmt_int(row[6]),
            row[7], row[8],
        ]))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\parbox{\textwidth}{\scriptsize \textit{Notes.} Part A is read from the frozen model, contract, and pipeline sources and from the RUN\_\allowbreak{}METADATA checkpoints; the parameter count is 365,944 and the binding bias is applied to action = 5 (Toggle) on a closed matching target door. In Part B, C0 uses an independently trained baseline checkpoint (seed 260716) built with the same recipe and could not generate eligible paired opportunities under single-process throughput degradation (effect UNKNOWN); C2 stopped at 428/1,000 under STOP\_\allowbreak{}BUDGET\_\allowbreak{}ESTIMATE. All five controller weights are independently trained, and the evaluation seed blocks are strictly disjoint. C1/C3/C4 completed 1,000 paired opportunities (7,000 episodes each) and passed all gates. Incomplete controllers are not zero.}",
        r"\end{table*}",
    ]
    (OUT_DIR / "TableS2_architecture_and_protocol.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_s3():
    headers = ["Work", "Version / venue", "State object", "Intervention",
               "Experimental unit / metric", "Overlap with V4",
               "Decisive difference", "Verification"]
    widths = [30, 18, 24, 34, 30, 28, 30, 28]
    rows = [
        ["How Strongly Should Task State Influence an LLM Agent?",
         "arXiv 2609.25686v1",
         "Assigned-project task graph; done bits and dependency edges",
         "Transcript, checklist, directive and enforcement; missing done bit / dependency corruption; receipt-based repair",
         "128 paired episodes per cell; strict success and decision-point consistency",
         "Explicit task-state corruption plus ledger repair",
         "No BabyAI forced Toggle; no ledger × task-hidden factorial",
         "Full text: official HTML, §§3.1–5.3 and Appendix D.4"],
        ["RIR: Rollback the World, Keep the Reflection",
         "arXiv 2609.18304v3",
         "LLM environment / trajectory plus reflection memory",
         "Environment or trajectory rollback; reflection retention; component ablations",
         "ALFWorld, ScienceWorld and GAIA success / reward / steps",
         "Joint recovery and component comparison",
         "Long-horizon LLM tasks, not BabyAI ledger × recurrent hidden",
         "Full text: official HTML, §§4.3–5.3 and Tables 1–3"],
        ["StateWise: Diagnosing and Repairing Persistent Operational State",
         "arXiv 2610.05241v1",
         "Persistent operational state of coding agents",
         "Counterfactual replanning and hierarchical resolver; typed evidence",
         "150 cases; overall correctness; component ablations",
         "Pre-action state diagnosis and repair",
         "No BabyAI / MiniGrid / RNN; no ledger × task-hidden split",
         "Full text: official HTML, §§1, 5–7"],
        ["AquaMend: Minimal Re-probing and Conditional Rollback",
         "arXiv 2609.28973v3",
         "Embodied latent belief; probe–belief–action graph",
         "Minimal re-probing plus conditional rollback",
         "32 paired scenarios; recovery and loss",
         "Paired rollback under latent failure",
         "Belief graph, not an explicit progress ledger",
         "Abstract and official raw snapshot (abstract-level verification)"],
        ["ChronoMem: Version Control and Semantic Rollback",
         "arXiv 2607.27773v1",
         "External agent memory versions",
         "Semantic version selection and rollback",
         "Version selection / QA / ROUGE",
         "Memory rollback",
         "Cross-session external memory, not single-interaction tracker and hidden",
         "Full text: official HTML, §§3–5"],
        ["AgentRewind: Recoverable Execution for Long-Horizon LLM Agents",
         "arXiv 2608.14380v1",
         "Agent context and workspace",
         "Synchronized context / workspace rollback; rewind memory",
         "50 paired continue-failure endpoints; 82 ablation tasks",
         "Rollback plus component ablation",
         "Workspace and context rollback, not BabyAI state components",
         "Full text: official HTML, Tables 4–5 and method sections"],
        ["R2D2: Recurrent Experience Replay",
         "ICLR 2019",
         "Recurrent RL hidden state",
         "Zero-state, stored-state and burn-in",
         "Replay sequences; Q-value discrepancy; DMLab / Atari",
         "Recurrent state staleness and initialization",
         "Training-time replay, not post-error recovery episodes",
         "Published PDF (ICLR 2019), §§3, 5–6 and Appendix Fig. 6"],
        ["RIPPLE",
         "arXiv 2610.31276v1",
         "Coding-agent recovery process",
         "Matched-prefix critique and recovery",
         "800 recoverable plus 400 non-deviating prefixes",
         "Matched-prefix paired recovery",
         "Coding tasks, not BabyAI ledger and hidden",
         "Full text: official HTML, §§1, 3–5 and Limitations"],
        ["Memory or a Clock?",
         "arXiv 2610.33816v1",
         "Recurrent LSTM hidden state vs time-step clock features",
         "Step-wise hidden zeroing vs clock-augmented MLP and linear probing",
         "XLand-MiniGrid success (95.0% LSTM, 91.7% MLP+clock, ~67.0% zeroed)",
         "Tests hidden reset and challenges pure-memory interpretations",
         "No post-fault fixed environment and no explicit ledger × task-hidden design",
         "Full text (arXiv HTML, §§3.8, 5–7)"],
        ["From Faulty Memories to Corrected Actions",
         "arXiv 2608.10502v2",
         "Persistent LLM memory store, plans and dependency graph",
         "Dependency-guided selective rollback and replay vs full reset",
         "150 controlled tool-use fault cases and 50-case stress test",
         "Selective rollback vs full reset comparison",
         "External text-memory graph, not BabyAI progress ledger vs GRU hidden state",
         "Full text (arXiv HTML, §§3–6)"],
    ]

    wb = Workbook()
    wb.remove(wb.active)
    ws = new_sheet(
        wb, "Comparison matrix",
        "Online Resource Table S3 | Comparison of experimental contracts across ten related studies",
        "Ten studies are compared on state object, intervention, experimental unit, overlap with the present design, "
        "decisive difference, and verification level. The matrix is a contract-difference table, not an exhaustive "
        "novelty claim.",
        8,
    )
    write_header(ws, 4, headers, widths)
    for i, row in enumerate(rows, start=5):
        write_row(ws, i, row, [None] * 8, fill=ALT_FILL if i % 2 == 0 else None)
        ws.row_dimensions[i].height = 52
    write_notes(ws, 5 + len(rows) + 1, [
        "Verification entries name the source and the sections, tables, or abstract level actually read. Abstract-level entries are marked explicitly.",
        "Adjacent in scope but outside the ten-study matrix are Aborted but Not Forgotten (arXiv:2608.15939v1), which examines serving-cache retention after transcript rollback; Safe to Resume? (arXiv:2608.29381v1), which characterizes recovery-boundary risks; DeltaBox (arXiv:2605.22781), which studies sandbox-level snapshots; and ACRFence (arXiv:2603.20625), which targets access-control fencing. None shares the present explicit-ledger × recurrent-hidden paired contract.",
    ], 8, height=44)
    page_setup(ws)
    wb.save(OUT_DIR / "TableS3_related_work_comparison.xlsx")

    lines = [
        r"% Requires \usepackage{booktabs,graphicx,array}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Online Resource Table S3: comparison of experimental contracts across ten related studies.}",
        r"\label{tab:related-work}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.2cm} >{\raggedright\arraybackslash}p{2.0cm} >{\raggedright\arraybackslash}p{2.5cm} >{\raggedright\arraybackslash}p{3.5cm} >{\raggedright\arraybackslash}p{3.1cm} >{\raggedright\arraybackslash}p{2.9cm} >{\raggedright\arraybackslash}p{3.1cm} >{\raggedright\arraybackslash}p{2.7cm}@{}}",
        r"\toprule",
        tex_row(headers),
        r"\midrule",
    ]
    for row in rows:
        lines.append(tex_row(row))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\parbox{\textwidth}{\scriptsize \textit{Notes.} Verification entries name the source and the sections, tables, or abstract level actually read; abstract-level entries are marked explicitly. Adjacent in scope but outside the ten-study matrix are Aborted but Not Forgotten (arXiv:2608.15939v1), which examines serving-cache retention after transcript rollback; Safe to Resume? (arXiv:2608.29381v1), which characterizes recovery-boundary risks; DeltaBox (arXiv:2605.22781), which studies sandbox-level snapshots; and ACRFence (arXiv:2603.20625), which targets access-control fencing. None shares the present explicit-ledger $\times$ recurrent-hidden paired contract. The matrix is a contract-difference table, not a claim that no related work exists.}",
        r"\end{table*}",
    ]
    (OUT_DIR / "TableS3_related_work_comparison.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if "--include-frozen-main-tables" in sys.argv:
        table1()
        table_s1()
    table_s2()
    table_s3()
    print("wrote clean TableS2_architecture_and_protocol and TableS3_related_work_comparison (.xlsx + .tex)")
    print("Table 1 and Table S1 were left untouched (frozen Gate-2 assets).")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build Main Fig. 1 (Controlled fault carrier, 2x2 factorial space, and 7-arm paired continuation).

Refined editorial edition:
- Clean architectural isometric BabyAI diorama (smooth continuous wall extrusions, zero seams)
- Non-overlapping 640042:22 progress badges, frustum rays layered cleanly beneath foreground walls,
  and distinct wall (#94A3B8) vs grey distractor door (#475569) in the 7x7x3 egocentric inset
- Isometric-angle-matched native magnifier lens + seamless fault transition seam
- Generous breathing room in Panel c between Forced-Toggle tracks, Autonomous N/Nz, and L/H/S bar
- 100% native PowerPoint vectors (0 images, 0 p:style shadows, 0 alpha transparency) at 6.85 x 5.80 in
"""

import json
import math
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DATA_CASE = HERE.parent / "data_extract" / "case_study_640042_22.json"
OUT_PPTX = HERE / "Fig1.pptx"

W_IN, H_IN = 6.85, 5.80
EMU_PER_IN = 914400
FONT = "Arial"

INK = "#17232C"
MUTED = "#46515C"
SUBTLE = "#64748B"
RULE = "#CBD5E1"
RULE_LT = "#E2E8F0"
WHITE = "#FFFFFF"

COBALT = "#2C5F8A"
COBALT_MID = "#5B8EC0"
COBALT_LT = "#DCE9F5"
COBALT_BG = "#EEF4FA"

TEAL = "#167C80"
TEAL_MID = "#5AB8B3"
TEAL_LT = "#DDF1EF"
TEAL_BG = "#EDF7F6"

PLUM = "#6D4C9E"
PLUM_MID = "#A78BFA"
PLUM_LT = "#EDE7F8"
PLUM_BG = "#F4F0FB"

BRICK = "#B84A5A"
BRICK_MID = "#DC6B7A"
BRICK_LT = "#FAE8EB"
BRICK_BG = "#FDF2F4"

AMBER = "#C96A29"
AMBER_LT = "#FEF3D6"
AMBER_RAY = "#D97706"

DOOR_MAP = {
    0: ("#DC2626", "#F87171", "#991B1B", "red"),
    1: ("#10B981", "#6EE7B7", "#047857", "green"),
    2: ("#2563EB", "#93C5FD", "#1D4ED8", "blue"),
    3: ("#7E57C2", "#C4B5FD", "#5B21B6", "purple"),
    4: ("#EAB308", "#FDE047", "#B45309", "yellow"),
    5: ("#475569", "#94A3B8", "#1E293B", "grey"),
}


def rgb(hex_c: str) -> RGBColor:
    return RGBColor.from_string(hex_c.lstrip("#"))


def drop_style(sp):
    st = sp._element.find(qn("p:style"))
    if st is not None:
        sp._element.remove(st)


def clear_shadow(sp):
    spPr = sp._element.find(qn("p:spPr"))
    if spPr is None:
        return
    for old in spPr.findall(qn("a:effectLst")):
        spPr.remove(old)
    etree.SubElement(spPr, qn("a:effectLst"))


def apply_font(run, size, color=INK, bold=False, italic=False, script=None):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = rgb(color)
    if script == "sup":
        f.size = Pt(max(size - 0.8, 4.3))
        f._element.set("baseline", "30000")
    elif script == "sub":
        f.size = Pt(max(size - 0.8, 4.3))
        f._element.set("baseline", "-25000")


def scripted_runs(text: str, size: float, color=INK, bold=False, italic=False):
    pat = re.compile(r"(T\*|N\*|π_θ|ℝ⁶⁴|ℝ¹²⁸|‖T\*‖₂|‖N\*‖₂)")
    runs = []
    pos = 0
    for m in pat.finditer(text):
        if m.start() > pos:
            runs.append((text[pos : m.start()], {"size": size, "color": color, "bold": bold, "italic": italic}))
        tok = m.group(1)
        if tok in ("T*", "N*"):
            runs.append((tok[0], {"size": size, "color": color, "bold": bold, "italic": italic}))
            runs.append(("*", {"size": size, "color": color, "bold": bold, "italic": italic, "script": "sup"}))
        elif tok == "π_θ":
            runs.append(("π", {"size": size, "color": color, "bold": bold, "italic": True}))
            runs.append(("θ", {"size": size, "color": color, "bold": bold, "italic": True, "script": "sub"}))
        elif tok == "ℝ⁶⁴":
            runs.append(("R", {"size": size, "color": color, "bold": bold, "italic": True}))
            runs.append(("64", {"size": size, "color": color, "bold": bold, "italic": False, "script": "sup"}))
        elif tok == "ℝ¹²⁸":
            runs.append(("R", {"size": size, "color": color, "bold": bold, "italic": True}))
            runs.append(("128", {"size": size, "color": color, "bold": bold, "italic": False, "script": "sup"}))
        elif tok in ("‖T*‖₂", "‖N*‖₂"):
            ch = tok[1]
            runs.append((f"||{ch}", {"size": size, "color": color, "bold": bold, "italic": italic}))
            runs.append(("*", {"size": size, "color": color, "bold": bold, "italic": italic, "script": "sup"}))
            runs.append(("||", {"size": size, "color": color, "bold": bold, "italic": italic}))
            runs.append(("2", {"size": size, "color": color, "bold": bold, "italic": italic, "script": "sub"}))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], {"size": size, "color": color, "bold": bold, "italic": italic}))
    return runs


def add_para(tf, runs, first, align=PP_ALIGN.LEFT, before=0, after=0, line=1.02):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    if line is not None:
        p.line_spacing = line
    for txt, opts in runs:
        r = p.add_run()
        r.text = txt
        apply_font(
            r,
            size=opts.get("size", 6.0),
            color=opts.get("color", INK),
            bold=opts.get("bold", False),
            italic=opts.get("italic", False),
            script=opts.get("script"),
        )


class VectorCanvas:
    def __init__(self, w_in=W_IN, h_in=H_IN):
        self.prs = Presentation()
        self.prs.slide_width = Inches(w_in)
        self.prs.slide_height = Inches(h_in)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self._bg = self.rect(0, 0, w_in, h_in, fill=WHITE, line=None)

    def _style_shape(self, sp, fill=None, line=None, lw=0.6, dash=None, radius=None):
        drop_style(sp)
        clear_shadow(sp)
        if fill is None:
            sp.fill.background()
        else:
            sp.fill.solid()
            sp.fill.fore_color.rgb = rgb(fill)
        if line is None:
            sp.line.fill.background()
        else:
            sp.line.fill.solid()
            sp.line.color.rgb = rgb(line)
            sp.line.width = Pt(lw)
            if dash is not None:
                sp.line.dash_style = dash
        if radius is not None and sp.adjustments:
            try:
                sp.adjustments[0] = radius
            except (IndexError, ValueError):
                pass
        return sp

    def rect(self, x, y, w, h, fill=None, line=None, lw=0.6, dash=None):
        sp = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        return self._style_shape(sp, fill=fill, line=line, lw=lw, dash=dash)

    def rrect(self, x, y, w, h, fill=None, line=None, lw=0.65, dash=None, radius=0.14):
        sp = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        return self._style_shape(sp, fill=fill, line=line, lw=lw, dash=dash, radius=radius)

    def circle(self, cx, cy, r, fill=None, line=None, lw=0.6, dash=None):
        sp = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
        return self._style_shape(sp, fill=fill, line=line, lw=lw, dash=dash)

    def tri(self, x, y, w, h, fill=None, line=None, lw=0.5, rot=0.0):
        sp = self.slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sp.rotation = rot
        return self._style_shape(sp, fill=fill, line=line, lw=lw)

    def poly(self, pts, fill=None, line=None, lw=0.5, dash=None, close=True):
        if len(pts) < 2:
            return None
        fb = self.slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
        fb.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=close)
        sp = fb.convert_to_shape()
        return self._style_shape(sp, fill=fill, line=line, lw=lw, dash=dash)

    def open_polyline(self, pts, line=MUTED, lw=0.8, dash=None, head=False, head_size="sm"):
        sp = self.poly(pts, fill=None, line=line, lw=lw, dash=dash, close=False)
        if head and sp is not None:
            ln = sp.line._get_or_add_ln()
            tail = etree.SubElement(ln, qn("a:tailEnd"))
            tail.set("type", "triangle")
            tail.set("w", head_size)
            tail.set("len", head_size)
        return sp

    def bezier(self, p0, c1, c2, p3, line=INK, lw=1.0, dash=None, head=True, head_size="med"):
        all_pts = [p0, c1, c2, p3]
        minx = min(p[0] for p in all_pts)
        miny = min(p[1] for p in all_pts)
        maxx = max(p[0] for p in all_pts)
        maxy = max(p[1] for p in all_pts)
        w = max(maxx - minx, 0.02)
        h = max(maxy - miny, 0.02)

        sp = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(minx), Inches(miny), Inches(w), Inches(h))
        drop_style(sp)
        clear_shadow(sp)
        spPr = sp._element.find(qn("p:spPr"))
        for old in list(spPr):
            if etree.QName(old).localname in ("prstGeom", "solidFill", "gradFill", "noFill", "ln"):
                spPr.remove(old)

        cust = etree.SubElement(spPr, qn("a:custGeom"))
        for tag in ("a:avLst", "a:gdLst", "a:ahLst", "a:cxnLst"):
            etree.SubElement(cust, qn(tag))
        etree.SubElement(cust, qn("a:rect"), l="l", t="t", r="r", b="b")
        plst = etree.SubElement(cust, qn("a:pathLst"))
        path = etree.SubElement(plst, qn("a:path"), w=str(round(w * EMU_PER_IN)), h=str(round(h * EMU_PER_IN)))

        def pt_el(parent, xy):
            etree.SubElement(
                parent,
                qn("a:pt"),
                x=str(round((xy[0] - minx) * EMU_PER_IN)),
                y=str(round((xy[1] - miny) * EMU_PER_IN)),
            )

        mv = etree.SubElement(path, qn("a:moveTo"))
        pt_el(mv, p0)
        cb = etree.SubElement(path, qn("a:cubicBezTo"))
        pt_el(cb, c1)
        pt_el(cb, c2)
        pt_el(cb, p3)

        etree.SubElement(spPr, qn("a:noFill"))
        sp.line.fill.solid()
        sp.line.color.rgb = rgb(line)
        sp.line.width = Pt(lw)
        if dash is not None:
            sp.line.dash_style = dash
        if head:
            ln = sp.line._get_or_add_ln()
            tail = etree.SubElement(ln, qn("a:tailEnd"))
            tail.set("type", "triangle")
            tail.set("w", head_size)
            tail.set("len", head_size)
        return sp

    def line(self, x1, y1, x2, y2, color=RULE, lw=0.6, dash=None, head=False, head_size="sm"):
        c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        drop_style(c)
        clear_shadow(c)
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(lw)
        if dash is not None:
            c.line.dash_style = dash
        if head:
            ln = c.line._get_or_add_ln()
            tl = etree.SubElement(ln, qn("a:tailEnd"))
            tl.set("type", "triangle")
            tl.set("w", head_size)
            tl.set("len", head_size)
        return c

    def text(self, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
        tb = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = anchor
        for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, attr, 0)
        for i, item in enumerate(paras):
            add_para(tf, item["runs"], i == 0, item.get("align", align),
                     item.get("before", 0), item.get("after", 0), item.get("line", 1.02))
        return tb

    def put(self, sp, paras, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER):
        tf = sp.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = anchor
        tf.margin_left = Inches(0.025)
        tf.margin_right = Inches(0.025)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        for i, item in enumerate(paras):
            add_para(tf, item["runs"], i == 0, item.get("align", align),
                     item.get("before", 0), item.get("after", 0), item.get("line", 1.0))

    def check_glyph(self, cx, cy, s=0.055, color=WHITE, lw=1.15):
        self.open_polyline([(cx - s * 0.55, cy + s * 0.05),
                            (cx - s * 0.10, cy + s * 0.50),
                            (cx + s * 0.60, cy - s * 0.45)],
                           line=color, lw=lw, head=False)

    def cross_glyph(self, cx, cy, s=0.045, color=BRICK, lw=1.15):
        self.line(cx - s, cy - s, cx + s, cy + s, color=color, lw=lw)
        self.line(cx - s, cy + s, cx + s, cy - s, color=color, lw=lw)

    def lock_glyph(self, cx, cy, body_color=PLUM, shackle_color=PLUM, scale=1.0):
        bw, bh = 0.085 * scale, 0.068 * scale
        sw, sh = 0.054 * scale, 0.048 * scale
        pts = [
            (cx - sw / 2, cy - bh * 0.15),
            (cx - sw / 2, cy - bh * 0.15 - sh * 0.65),
            (cx - sw * 0.25, cy - bh * 0.15 - sh),
            (cx + sw * 0.25, cy - bh * 0.15 - sh),
            (cx + sw / 2, cy - bh * 0.15 - sh * 0.65),
            (cx + sw / 2, cy - bh * 0.15),
        ]
        self.open_polyline(pts, line=shackle_color, lw=0.9 * scale, head=False)
        self.rrect(cx - bw / 2, cy - bh * 0.2, bw, bh, fill=body_color, line=WHITE, lw=0.35, radius=0.18)
        self.circle(cx, cy + bh * 0.13, 0.011 * scale, fill=WHITE, line=None)

    def tensor_prism(self, x0, y0, ux, uy, n_cells, dx, dy, h, front_col, top_col, end_col, stroke_col,
                     filled_count=None, empty_front="#F5FAF9", empty_top="#FFFFFF"):
        sx, sy = ux / n_cells, uy / n_cells
        if filled_count is None:
            filled_count = n_cells
        for k in reversed(range(n_cells)):
            ax, ay = x0 + k * sx, y0 + k * sy
            bx, by = ax + sx, ay + sy
            is_fill = k < filled_count
            cf = front_col if is_fill else empty_front
            ct = top_col if is_fill else empty_top
            sc = stroke_col if is_fill else "#CBD5E1"
            self.poly([(ax + dx, ay + dy), (bx + dx, by + dy), (bx, by), (ax, ay)],
                      fill=ct, line=sc, lw=0.35)
            self.poly([(ax, ay), (bx, by), (bx, by + h), (ax, ay + h)],
                      fill=cf, line=sc, lw=0.38)
        self.poly([(x0 + dx, y0 + dy), (x0, y0), (x0, y0 + h), (x0 + dx, y0 + dy + h)],
                  fill=end_col, line=stroke_col, lw=0.4)


def draw_iso_extrusion(fig: VectorCanvas, iso_fn, u0, v0, u1, v1, h, front_u_col, front_v_col, top_col, border="#94A3B8"):
    """Draw ONE continuous smooth architectural wall prism (zero inner cube seams!)."""
    p00, p10, p11, p01 = iso_fn(u0, v0), iso_fn(u1, v0), iso_fn(u1, v1), iso_fn(u0, v1)
    t00, t10, t11, t01 = iso_fn(u0, v0, h), iso_fn(u1, v0, h), iso_fn(u1, v1, h), iso_fn(u0, v1, h)
    # Visible South-West face (along +u, at v=v1) & South-East face (along +v, at u=u1) & Top cap
    fig.poly([p01, p11, t11, t01], fill=front_u_col, line=border, lw=0.4)
    fig.poly([p10, p11, t11, t10], fill=front_v_col, line=border, lw=0.4)
    fig.poly([t00, t10, t11, t01], fill=top_col, line=border, lw=0.42)


def draw_iso_door(fig: VectorCanvas, iso_fn, gx, gy, ccode, orientation="ns", opened=False, h=0.19):
    fc, tc, sc, _ = DOOR_MAP[ccode]
    if not opened:
        if orientation == "ns":
            u0, u1, v0, v1 = gx + 0.32, gx + 0.68, gy + 0.04, gy + 0.96
        else:
            u0, u1, v0, v1 = gx + 0.04, gx + 0.96, gy + 0.32, gy + 0.68
        p00, p10, p11, p01 = iso_fn(u0, v0), iso_fn(u1, v0), iso_fn(u1, v1), iso_fn(u0, v1)
        t00, t10, t11, t01 = iso_fn(u0, v0, h), iso_fn(u1, v0, h), iso_fn(u1, v1, h), iso_fn(u0, v1, h)
        fig.poly([p01, p11, t11, t01], fill=fc, line=sc, lw=0.45)
        fig.poly([p10, p11, t11, t10], fill=sc, line=sc, lw=0.45)
        fig.poly([t00, t10, t11, t01], fill=tc, line=sc, lw=0.4)
        hm = ((p01[0] + p11[0] + t11[0] + t01[0]) / 4, (p01[1] + p11[1] + t11[1] + t01[1]) / 4)
        fig.circle(hm[0], hm[1], 0.013, fill=WHITE, line=None)
    else:
        # Open purple door leaf swung flat along room boundary
        u0, u1, v0, v1 = gx + 0.08, gx + 0.88, gy + 0.72, gy + 0.94
        p00, p10, p11, p01 = iso_fn(u0, v0), iso_fn(u1, v0), iso_fn(u1, v1), iso_fn(u0, v1)
        t00, t10, t11, t01 = iso_fn(u0, v0, h), iso_fn(u1, v0, h), iso_fn(u1, v1, h), iso_fn(u0, v1, h)
        fig.poly([p01, p11, t11, t01], fill=fc, line=sc, lw=0.45)
        fig.poly([t00, t10, t11, t01], fill=tc, line=sc, lw=0.4)


def build():
    case = json.loads(DATA_CASE.read_text(encoding="utf-8"))
    fig = VectorCanvas(W_IN, H_IN)

    # =========================================================================
    # PANEL a: Carrier Diorama + 3D Prisms + Snapshot / Magnified Toggle / Fault
    # =========================================================================
    fig.text(0.08, 0.055, 0.20, 0.18, [{"runs": [("a", {"size": 10.5, "bold": True, "color": INK})]}])
    fig.text(0.24, 0.060, 6.48, 0.18, [
        {"runs": [("Controlled isolation carrier, dual-state forward anatomy, and forced Toggle", {"size": 8.4, "bold": True, "color": INK})]}
    ])
    fig.text(0.24, 0.225, 6.48, 0.15, [
        {"runs": [(f"Example trajectory: Seed {case['seed']}, event step {case['opportunity_step']}  ·  Mission: \"{case['mission']}\"", {"size": 5.2, "color": MUTED})]}
    ])

    # ---- Zone 1: Compact Goal Stages Strip + Smooth Isometric Room ----
    fig.text(0.08, 0.425, 0.48, 0.13, [{"runs": [("Goal order:", {"size": 4.9, "bold": True, "color": SUBTLE})]}], anchor=MSO_ANCHOR.MIDDLE)
    stages = [
        (0.55, "#7E57C2", "check", "1. purple (t=13)", 0.49),
        (1.24, "#EAB308", "bang",  "2. yellow (goal)", 0.51),
        (1.94, "#10B981", "dot",   "3. green", 0.36),
    ]
    for idx, (bx, bcol, kind, cap, cap_w) in enumerate(stages):
        sq = fig.rrect(bx, 0.43, 0.112, 0.112, fill=bcol, line=INK, lw=0.38, radius=0.22)
        if kind == "check":
            fig.check_glyph(bx + 0.056, 0.486, s=0.036, color=WHITE, lw=1.0)
        elif kind == "bang":
            fig.put(sq, [{"runs": [("!", {"size": 5.6, "bold": True, "color": INK})]}])
        else:
            fig.circle(bx + 0.056, 0.486, 0.015, fill=WHITE, line=None)
        fig.text(bx + 0.128, 0.425, cap_w, 0.13, [
            {"runs": [(cap, {"size": 4.3, "bold": (idx == 1), "color": INK if idx == 1 else MUTED})]}
        ], anchor=MSO_ANCHOR.MIDDLE)
        if idx < 2:
            ax1 = bx + 0.130 + cap_w - 0.015
            ax2 = stages[idx + 1][0] - 0.025
            fig.line(ax1, 0.486, ax2, 0.486, color=SUBTLE, lw=0.55, head=True, head_size="sm")

    # Isometric 3D Room coordinates (shifted cleanly down to y >= 0.90!)
    V0x, V0y = 0.98, 0.96
    ux, uy = 0.142, 0.064
    vx, vy = -0.130, 0.066

    def iso(u, v, z=0.0):
        return (V0x + u * ux + v * vx, V0y + u * uy + v * vy - z)

    # Layer 1: Zoomed 7x7 egocentric projection cone BEFORE room pedestal so room sits crisp in front!
    ix0, iy0, ics = 0.12, 2.04, 0.125  # 7 x 0.125 = 0.875 in
    ap_ray = iso(1.5, 1.5, 0.01)
    fig.poly([ap_ray, (ix0 + 0.01, iy0 + 0.01), (ix0 + 7 * ics - 0.01, iy0 + 0.01)],
             fill=AMBER_LT, line=None)
    fig.line(ap_ray[0], ap_ray[1], ix0, iy0, color=AMBER_RAY, lw=0.55, dash=MSO_LINE_DASH_STYLE.DASH)
    fig.line(ap_ray[0], ap_ray[1], ix0 + 7 * ics, iy0, color=AMBER_RAY, lw=0.55, dash=MSO_LINE_DASH_STYLE.DASH)

    # Layer 2: Room base pedestal (continuous thickness)
    p_bot_l = iso(0, 6); p_front = iso(7, 6); p_bot_r = iso(7, 0)
    slab_d = 0.040
    fig.poly([p_bot_l, p_front, (p_front[0], p_front[1] + slab_d), (p_bot_l[0], p_bot_l[1] + slab_d)],
             fill="#CBD5E1", line="#94A3B8", lw=0.45)
    fig.poly([p_front, p_bot_r, (p_bot_r[0], p_bot_r[1] + slab_d), (p_front[0], p_front[1] + slab_d)],
             fill="#E2E8F0", line="#94A3B8", lw=0.45)

    # Layer 3: Floor tiles + subtle golden observation carpet on (0..1, 0..3)
    obs_cells = {(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)}
    for gy in range(6):
        for gx in range(7):
            fl = AMBER_LT if (gx, gy) in obs_cells else ("#F8FAFC" if gx <= 5 else "#EFF3F8")
            el = "#E5C07B" if (gx, gy) in obs_cells else "#CBD5E1"
            fig.poly([iso(gx, gy), iso(gx + 1, gy), iso(gx + 1, gy + 1), iso(gx, gy + 1)],
                     fill=fl, line=el, lw=0.35)

    # Forced-Toggle doorway zone outline at (0,1)-(1,1)
    fig.poly([iso(0.06, 1.06), iso(1.94, 1.06), iso(1.94, 1.94), iso(0.06, 1.94)],
             fill=None, line=BRICK, lw=0.75, dash=MSO_LINE_DASH_STYLE.DASH)

    # Layer 4: Dashed prefix trajectory t = 0..22
    room = case["room_reconstruction"]
    pts_w = []
    for p in room["prefix_path"]:
        pt = (p["x"], p["y"])
        if not pts_w or pts_w[-1] != pt:
            pts_w.append(pt)
    fig.open_polyline([iso(px + 0.5, py + 0.5) for px, py in pts_w],
                      line=COBALT, lw=0.95, dash=MSO_LINE_DASH_STYLE.DASH, head=False)
    s_pt = iso(3.5, 3.5)
    p13_pt = iso(4.5, 4.5)
    fig.circle(s_pt[0], s_pt[1], 0.026, fill=WHITE, line=COBALT, lw=0.8)
    fig.circle(p13_pt[0], p13_pt[1], 0.026, fill="#7E57C2", line=WHITE, lw=0.45)

    # Layer 5: Back continuous walls + Back doors (YC at (1,0), KC at (0,1))
    wh = 0.21
    # Back-right wall y=0 segments: (0,0)-(1,0), Yellow door (1,0), (2,0)-(7,0)
    draw_iso_extrusion(fig, iso, 0, 0, 1, 1, wh, "#D5DCE3", "#E6EAF0", "#F8FAFC")
    draw_iso_door(fig, iso, 1, 0, 4, orientation="ew", opened=False, h=wh * 0.85)
    draw_iso_extrusion(fig, iso, 2, 0, 7, 1, wh, "#D5DCE3", "#E6EAF0", "#F8FAFC")
    # Back-left wall x=0: Grey door KC at (0,1), then continuous wall (0,2)-(1,5)
    draw_iso_door(fig, iso, 0, 1, 5, orientation="ns", opened=False, h=wh * 0.85)
    draw_iso_extrusion(fig, iso, 0, 2, 1, 5, wh, "#D5DCE3", "#E6EAF0", "#F8FAFC")

    # Layer 6: Agent at (1,1) facing Left (-u, directly at grey door KC)
    ap = iso(1.5, 1.5, 0.02)
    fig.circle(ap[0], ap[1] + 0.014, 0.040, fill=COBALT_MID, line=WHITE, lw=0.4)
    fig.poly([iso(1.12, 1.5, 0.03), iso(1.78, 1.24, 0.03), iso(1.78, 1.76, 0.03)],
             fill=COBALT, line=WHITE, lw=0.55)

    # Layer 7: Cutaway partition x=5 & front wall y=5 (drawn cleanly ON TOP of floor/rays!)
    wh_cut = wh * 0.42
    # Partition x=5: (5,1)-(6,4) then Open Purple Door PO at (5,4)
    draw_iso_extrusion(fig, iso, 5, 1, 6, 4, wh_cut, "#D5DCE3", "#E6EAF0", "#F8FAFC")
    draw_iso_door(fig, iso, 5, 4, 3, orientation="ns", opened=True, h=wh * 0.65)
    # Front wall y=5: (0,5)-(2,6), Green door GC at (2,5), (3,5)-(7,6)
    draw_iso_extrusion(fig, iso, 0, 5, 2, 6, wh_cut, "#CFD7DF", "#E6EAF0", "#F8FAFC")
    draw_iso_door(fig, iso, 2, 5, 1, orientation="ew", opened=False, h=wh * 0.72)
    draw_iso_extrusion(fig, iso, 3, 5, 7, 6, wh_cut, "#CFD7DF", "#E6EAF0", "#F8FAFC")

    # Crisp clean door callouts anchored strictly around exterior of room (ZERO overlap with badges/walls!)
    kc_lbl = iso(0.3, 1.0, wh + 0.05)
    yc_lbl = iso(1.9, 0.2, wh + 0.05)
    po_lbl = iso(5.8, 4.3, wh_cut + 0.04)
    gc_lbl = iso(2.5, 6.2, 0.0)
    fig.text(kc_lbl[0] - 0.56, kc_lbl[1] - 0.11, 0.62, 0.11,
             [{"runs": [("grey (front)", {"size": 4.4, "bold": True, "color": "#334155"})], "align": PP_ALIGN.RIGHT}])
    fig.text(yc_lbl[0] - 0.02, yc_lbl[1] - 0.11, 0.64, 0.11,
             [{"runs": [("yellow target", {"size": 4.4, "bold": True, "color": "#B45309"})], "align": PP_ALIGN.LEFT}])
    fig.text(po_lbl[0] + 0.04, po_lbl[1] - 0.01, 0.62, 0.11,
             [{"runs": [("purple (open)", {"size": 4.4, "bold": True, "color": "#5B21B6"})], "align": PP_ALIGN.LEFT}])
    fig.text(gc_lbl[0] + 0.08, gc_lbl[1] - 0.02, 0.66, 0.11,
             [{"runs": [("green (stage 2)", {"size": 4.4, "bold": True, "color": "#047857"})], "align": PP_ALIGN.LEFT}])

    # Layer 8: Zoomed 7x7x3 egocentric inset (standard MiniGrid egocentric view: agent at (3,6) facing UP!)
    # ex runs left->right (0..6), ey runs top/far->agent row (0..6), so obs7[3][5] = grey door ahead, obs7[4][6] = yellow door on agent's RIGHT!
    obs7 = case["event_pre_action_7x7_image"]
    for ey in range(7):
        for ex in range(7):
            cx = ix0 + ex * ics
            cy = iy0 + ey * ics
            ot, ocol, ost = obs7[ex][ey]
            if ot == 2:
                fig.rect(cx, cy, ics, ics, fill="#94A3B8", line="#64748B", lw=0.3)
            elif ot == 4:
                fc, _, sc, _ = DOOR_MAP[ocol]
                fig.rect(cx, cy, ics, ics, fill=fc, line=sc, lw=0.45)
                if ost == 1:
                    fig.rect(cx + ics * 0.62, cy + ics * 0.38, 0.022, 0.022, fill=WHITE, line=None)
            elif ot == 1:
                fig.rect(cx, cy, ics, ics, fill=WHITE, line="#CBD5E1", lw=0.28)
            else:
                fig.rect(cx, cy, ics, ics, fill="#F1F5F9", line="#E2E8F0", lw=0.22)
    fig.tri(ix0 + 3 * ics + 0.02, iy0 + 6 * ics + 0.02, ics - 0.04, ics - 0.04,
            fill=COBALT, line=WHITE, lw=0.4, rot=0.0)
    fig.rect(ix0, iy0, 7 * ics, 7 * ics, fill=None, line=AMBER_RAY, lw=0.8)
    fig.text(ix0 - 0.03, iy0 + 7 * ics + 0.03, 0.94, 0.13, [
        {"runs": [("7×7×3 obs (facing up)", {"size": 4.9, "bold": True, "color": INK})], "align": PP_ALIGN.CENTER}
    ])

    fig.text(1.06, 2.08, 1.24, 0.90, [
        {"runs": [("Frozen step-22 carrier", {"size": 5.2, "bold": True, "color": COBALT})], "after": 1.5},
        {"runs": [("Grey door (0,1): ", {"size": 4.8, "bold": True, "color": "#334155"}),
                  ("distractor in front", {"size": 4.8, "color": MUTED})], "line": 1.08},
        {"runs": [("Yellow (1,0): ", {"size": 4.8, "bold": True, "color": "#B45309"}),
                  ("active stage-1 goal", {"size": 4.8, "color": MUTED})], "line": 1.08},
        {"runs": [("Dashed path: ", {"size": 4.8, "bold": True, "color": COBALT}),
                  ("common prefix t = 0..22", {"size": 4.8, "color": MUTED})], "line": 1.08},
    ])

    # ---- Zone 2: 3D Segmented Tensor Prisms -> Recurrent Controller ----
    fig.poly([(2.55, 0.88), (3.18, 0.65), (3.58, 1.28), (3.58, 1.40)], fill=TEAL_BG, line=None)
    fig.poly([(2.55, 1.50), (3.18, 1.28), (3.58, 1.42), (3.58, 1.54)], fill=PLUM_BG, line=None)
    fig.poly([(2.55, 2.16), (3.18, 1.92), (3.58, 1.56), (3.58, 1.70)], fill=COBALT_BG, line=None)

    fig.text(2.40, 0.51, 1.10, 0.22, [
        {"runs": [("Explicit ledger (1,1)", {"size": 5.3, "bold": True, "color": TEAL})]},
        {"runs": [("stage 1 · 1 write", {"size": 4.6, "color": MUTED})]},
    ])
    fig.tensor_prism(2.44, 0.94, ux=0.78, uy=-0.24, n_cells=6, dx=-0.045, dy=-0.032, h=0.125,
                     front_col=TEAL, top_col=TEAL_MID, end_col="#0E595C", stroke_col=WHITE, filled_count=2)

    fig.text(2.40, 1.16, 1.10, 0.22, [
        {"runs": scripted_runs("Task-hidden T* ∈ ℝ⁶⁴", 5.3, color=PLUM, bold=True)},
        {"runs": scripted_runs("‖T*‖₂ = 6.39", 4.6, color=MUTED)},
    ])
    fig.tensor_prism(2.44, 1.56, ux=0.78, uy=-0.24, n_cells=12, dx=-0.045, dy=-0.032, h=0.125,
                     front_col=PLUM, top_col=PLUM_MID, end_col="#4C3375", stroke_col=WHITE)

    fig.text(2.40, 1.80, 1.10, 0.22, [
        {"runs": scripted_runs("Nav-hidden N* ∈ ℝ¹²⁸", 5.3, color=COBALT, bold=True)},
        {"runs": scripted_runs("‖N*‖₂ = 9.50", 4.6, color=MUTED)},
    ])
    fig.tensor_prism(2.44, 2.22, ux=0.78, uy=-0.24, n_cells=14, dx=-0.045, dy=-0.032, h=0.125,
                     front_col=COBALT, top_col=COBALT_MID, end_col="#1B4263", stroke_col=WHITE)

    fig.line(2.04, 1.52, 2.38, 1.52, color=SUBTLE, lw=0.8, head=True, head_size="sm")

    cx_ctrl, cy_ctrl, cw_ctrl, ch_ctrl = 3.58, 1.28, 0.86, 0.44
    ctrl_box = fig.rrect(cx_ctrl, cy_ctrl, cw_ctrl, ch_ctrl, fill="#F8FAFC", line=COBALT, lw=1.0, radius=0.18)
    fig.put(ctrl_box, [
        {"runs": [("Controller ", {"size": 6.0, "bold": True, "color": INK}),
                  ("π", {"size": 6.0, "bold": True, "italic": True, "color": COBALT}),
                  ("θ", {"size": 5.2, "bold": True, "italic": True, "color": COBALT, "script": "sub"})]},
        {"runs": [("forward pass (t = 22)", {"size": 4.7, "color": MUTED})]},
    ])

    fig.line(cx_ctrl + cw_ctrl / 2, cy_ctrl + ch_ctrl, cx_ctrl + cw_ctrl / 2, 2.02, color=SUBTLE, lw=0.7)
    prop_pill = fig.rrect(3.20, 2.02, 1.42, 0.40, fill=BRICK_BG, line=BRICK_MID, lw=0.75, radius=0.20)
    fig.put(prop_pill, [
        {"runs": [("Proposes TurnRight (+8.55)", {"size": 4.85, "bold": True, "color": INK})]},
        {"runs": [("vs Toggle −3.46; ", {"size": 4.35, "color": MUTED}),
                  ("harness forces Toggle = 5", {"size": 4.35, "bold": True, "color": BRICK})]},
    ])

    # ---- Zone 3: Snapshot ↑ · Magnified Forced Toggle → · Fault Write ↘ ----
    fig.open_polyline([(cx_ctrl + cw_ctrl * 0.5, cy_ctrl), (cx_ctrl + cw_ctrl * 0.5, 0.66), (4.68, 0.66)],
                      line=SUBTLE, lw=0.85, head=True, head_size="sm")
    fig.poly([(4.72, 0.54), (4.82, 0.54), (4.82, 0.70), (4.77, 0.65), (4.72, 0.70)],
             fill=TEAL, line=INK, lw=0.45)
    fig.text(4.88, 0.52, 1.90, 0.16, [
        {"runs": [("Post-forward, pre-action snapshot", {"size": 5.6, "bold": True, "color": INK})]}
    ])
    for ty, tlbl, tf_c, tb_c, tval in [
        (0.70, "Ledger", TEAL_LT, TEAL, "(1, 1)"),
        (0.86, "Task", PLUM_LT, PLUM, "T*"),
        (1.02, "Nav", COBALT_LT, COBALT, "N*"),
    ]:
        fig.text(4.72, ty, 0.42, 0.13, [{"runs": [(tlbl, {"size": 4.7, "color": MUTED})]}], anchor=MSO_ANCHOR.MIDDLE)
        tr = fig.rrect(5.16, ty + 0.01, 1.48, 0.12, fill=tf_c, line=tb_c, lw=0.45, radius=0.35)
        fig.put(tr, [{"runs": scripted_runs(tval, 4.9, color=INK, bold=True)}])

    # Middle branch: Forced Toggle + Vector Padlock + Isometric Magnifier Lens
    fig.line(cx_ctrl + cw_ctrl, 1.50, 5.56, 1.50, color=BRICK, lw=1.15, head=True, head_size="med")
    fig.lock_glyph(4.80, 1.36, body_color=BRICK, shackle_color=BRICK, scale=1.0)
    fig.text(4.90, 1.28, 0.72, 0.22, [
        {"runs": [("Forced Toggle", {"size": 5.1, "bold": True, "color": BRICK})]},
        {"runs": [("action = 5", {"size": 4.6, "color": MUTED})]},
    ])

    mx, my, mr = 5.96, 1.56, 0.30
    fig.open_polyline([(mx + 0.20, my + 0.20), (mx + 0.38, my + 0.38)], line="#334155", lw=3.2, head=False)
    fig.circle(mx, my, mr, fill="#F8FAFC", line="#64748B", lw=1.7)
    fig.circle(mx, my, mr - 0.025, fill=WHITE, line="#E2E8F0", lw=0.4)
    r_in = mr - 0.035
    for ux_c, uy_c in [(1.0, 0.46), (-0.95, 0.48)]:
        nm = math.hypot(ux_c, uy_c)
        vx_c, vy_c = ux_c / nm, uy_c / nm
        nx_c, ny_c = -vy_c, vx_c
        for off in (-0.17, -0.085, 0.0, 0.085, 0.17):
            ll = math.sqrt(max(r_in * r_in - off * off, 0.0))
            if ll > 0.02:
                fig.line(mx + nx_c * off - vx_c * ll, my + ny_c * off - vy_c * ll,
                         mx + nx_c * off + vx_c * ll, my + ny_c * off + vy_c * ll,
                         color="#E2E8F0", lw=0.45)
    # Grey door inside lens aligned to room +v isometric angle (-0.130, +0.066)
    fig.poly([(mx - 0.03, my + 0.10), (mx + 0.10, my + 0.03), (mx + 0.10, my - 0.15), (mx - 0.03, my - 0.08)],
             fill="#475569", line="#1E293B", lw=0.55)
    fig.poly([(mx - 0.03, my - 0.08), (mx + 0.10, my - 0.15), (mx + 0.07, my - 0.17), (mx - 0.06, my - 0.10)],
             fill="#94A3B8", line="#1E293B", lw=0.4)
    fig.line(mx - 0.18, my + 0.07, mx - 0.03, my - 0.01, color=BRICK, lw=1.1, head=True, head_size="sm")
    fig.text(6.30, 1.34, 0.50, 0.48, [
        {"runs": [("Grey door", {"size": 4.6, "bold": True, "color": INK})]},
        {"runs": [("opens;", {"size": 4.6, "bold": True, "color": INK})]},
        {"runs": [("env step", {"size": 4.5, "color": MUTED})]},
        {"runs": [("retained", {"size": 4.5, "color": MUTED})]},
    ])

    # Faulty state write branch (clean centered cross inside faulted zone!)
    fig.bezier((4.86, 1.52), (5.05, 1.60), (5.16, 1.82), (5.18, 2.06), line=BRICK, lw=1.1, head=True, head_size="sm")
    fig.text(4.78, 2.08, 2.00, 0.16, [
        {"runs": [("Faulty state write", {"size": 5.5, "bold": True, "color": BRICK})], "align": PP_ALIGN.LEFT}
    ])
    fig.text(4.72, 2.26, 0.42, 0.13, [{"runs": [("Ledger", {"size": 4.7, "color": MUTED})]}], anchor=MSO_ANCHOR.MIDDLE)
    pL_prev = fig.rrect(5.16, 2.265, 0.56, 0.12, fill=TEAL_LT, line=TEAL, lw=0.45, radius=0.35)
    fig.put(pL_prev, [{"runs": [("(1,1)", {"size": 4.5, "bold": True, "color": TEAL})]}])
    pL_err = fig.rrect(5.84, 2.265, 0.80, 0.12, fill=BRICK_LT, line=BRICK, lw=0.45, radius=0.35)
    fig.cross_glyph(5.78, 2.325, s=0.032, color=BRICK, lw=1.05)
    fig.put(pL_err, [{"runs": [("→ (2,2)", {"size": 4.6, "bold": True, "color": BRICK})]}])

    fig.text(4.72, 2.42, 0.42, 0.13, [{"runs": [("Task", {"size": 4.7, "color": MUTED})]}], anchor=MSO_ANCHOR.MIDDLE)
    tr_z = fig.rrect(5.16, 2.425, 0.24, 0.12, fill=BRICK, line=BRICK, lw=0.45, radius=0.30)
    fig.put(tr_z, [{"runs": [("0", {"size": 4.8, "bold": True, "color": WHITE})]}])
    tr_zr = fig.rrect(5.42, 2.425, 1.22, 0.12, fill=BRICK_BG, line=BRICK_MID, lw=0.4, radius=0.30)
    fig.put(tr_zr, [{"runs": scripted_runs("T* cleared to 0", 4.6, color=BRICK, bold=True)}])

    fig.text(4.72, 2.58, 0.42, 0.13, [{"runs": [("Nav", {"size": 4.7, "color": MUTED})]}], anchor=MSO_ANCHOR.MIDDLE)
    tr_n = fig.rrect(5.16, 2.585, 1.48, 0.12, fill=COBALT_LT, line=COBALT, lw=0.45, radius=0.35)
    fig.put(tr_n, [{"runs": scripted_runs("N* retained", 4.7, color=INK, bold=True)}])

    fig.text(4.72, 2.78, 2.05, 0.26, [
        {"runs": [("Post-action observation shared across ", {"size": 4.6, "color": MUTED}),
                  ("00/01/10/11/R only", {"size": 4.6, "bold": True, "color": COBALT}),
                  ("; N and Nz follow distinct paths.", {"size": 4.6, "color": MUTED})], "line": 1.08}
    ])

    fig.line(0.08, 3.12, 6.77, 3.12, color=RULE, lw=0.55)

    # =========================================================================
    # PANEL b: Borderless Track-Strip 2x2 Factorial Space (left bottom)
    # =========================================================================
    fig.text(0.08, 3.18, 0.18, 0.18, [{"runs": [("b", {"size": 10.5, "bold": True, "color": INK})]}])
    fig.text(0.24, 3.185, 2.40, 0.16, [
        {"runs": [("2×2 factorial repair space", {"size": 8.0, "bold": True, "color": INK})]}
    ])
    fig.text(0.24, 3.345, 2.40, 0.13, [
        {"runs": [("Identical forced Toggle; only (L, T) are edited", {"size": 5.0, "color": MUTED})]}
    ])

    bx0, by0 = 0.62, 3.68
    cw, ch = 1.00, 0.80
    fig.rect(bx0 + cw + 0.03, by0 + ch + 0.03, cw - 0.04, ch - 0.04, fill=TEAL_BG, line=TEAL, lw=0.7)
    fig.line(bx0 + cw, by0 - 0.14, bx0 + cw, by0 + 2 * ch, color=RULE, lw=0.65)
    fig.line(0.10, by0 + ch, bx0 + 2 * cw, by0 + ch, color=RULE, lw=0.65)

    fig.text(bx0, by0 - 0.16, cw, 0.14, [{"runs": [("task-hidden = 0", {"size": 5.3, "bold": True, "color": BRICK})], "align": PP_ALIGN.CENTER}])
    fig.text(bx0 + cw, by0 - 0.16, cw, 0.14, [{"runs": scripted_runs("task-hidden = T*", 5.3, color=PLUM, bold=True), "align": PP_ALIGN.CENTER}])
    fig.text(0.08, by0 + 0.25, 0.52, 0.30, [
        {"runs": [("ledger", {"size": 5.1, "bold": True, "color": BRICK})], "align": PP_ALIGN.RIGHT},
        {"runs": [("(2,2) fault", {"size": 4.9, "color": MUTED})], "align": PP_ALIGN.RIGHT},
    ])
    fig.text(0.08, by0 + ch + 0.25, 0.52, 0.30, [
        {"runs": [("ledger", {"size": 5.1, "bold": True, "color": TEAL})], "align": PP_ALIGN.RIGHT},
        {"runs": [("(1,1) fixed", {"size": 4.9, "color": MUTED})], "align": PP_ALIGN.RIGHT},
    ])

    quad_specs = [
        (0, 0, "00", "no repair", False, False),
        (1, 0, "01", "T* restored", False, True),
        (0, 1, "10", "ledger fixed", True, False),
        (1, 1, "11", "joint repair", True, True),
    ]
    for col_i, row_i, arm_id, sub_lbl, l_fix, t_keep in quad_specs:
        qx = bx0 + col_i * cw + 0.06
        qy = by0 + row_i * ch + 0.05
        fig.text(qx, qy, 0.88, 0.14, [
            {"runs": [(f"{arm_id}  ", {"size": 6.4, "bold": True, "color": TEAL if (l_fix and t_keep) else INK}),
                      (sub_lbl, {"size": 4.8, "color": MUTED})]}
        ])
        yL = qy + 0.18
        if l_fix:
            trL = fig.rrect(qx, yL, 0.78, 0.125, fill=TEAL_LT, line=TEAL, lw=0.45, radius=0.35)
            fig.put(trL, [{"runs": [("L (1,1)", {"size": 4.6, "bold": True, "color": TEAL})]}])
        else:
            trL = fig.rrect(qx, yL, 0.78, 0.125, fill=BRICK_LT, line=BRICK, lw=0.45, radius=0.35)
            fig.put(trL, [{"runs": [("L (2,2)", {"size": 4.6, "bold": True, "color": BRICK})]}])
        yT = qy + 0.35
        if t_keep:
            trT = fig.rrect(qx, yT, 0.72, 0.125, fill=PLUM_LT, line=PLUM, lw=0.45, radius=0.35)
            fig.put(trT, [{"runs": scripted_runs("T*", 4.6, color=PLUM, bold=True)}])
            fig.lock_glyph(qx + 0.81, yT + 0.068, body_color=PLUM, shackle_color=PLUM, scale=0.82)
        else:
            trT0 = fig.rrect(qx, yT, 0.22, 0.125, fill=BRICK, line=BRICK, lw=0.4, radius=0.30)
            fig.put(trT0, [{"runs": [("0", {"size": 4.5, "bold": True, "color": WHITE})]}])
            trTr = fig.rrect(qx + 0.24, yT, 0.54, 0.125, fill=BRICK_BG, line=BRICK_MID, lw=0.35, radius=0.30)
            fig.put(trTr, [{"runs": [("zeroed", {"size": 4.4, "color": BRICK})]}])
        yN = qy + 0.52
        trN = fig.rrect(qx, yN, 0.78, 0.125, fill=COBALT_LT, line=COBALT, lw=0.45, radius=0.35)
        fig.put(trN, [{"runs": scripted_runs("N*", 4.6, color=COBALT, bold=True)}])

    fig.text(0.10, 5.36, 2.55, 0.16, [
        {"runs": scripted_runs("Nav-hidden N* stays intact across all four cells.", 4.7, color=MUTED)}
    ])

    fig.line(2.74, 3.18, 2.74, 5.52, color=RULE, lw=0.55)

    # =========================================================================
    # PANEL c: Seven-Arm Paired Continuation & Preregistered Contrasts
    # =========================================================================
    fig.text(2.83, 3.18, 0.18, 0.18, [{"runs": [("c", {"size": 10.5, "bold": True, "color": INK})]}])
    fig.text(2.99, 3.185, 3.75, 0.16, [
        {"runs": [("Seven-arm paired continuation and preregistered contrasts", {"size": 8.0, "bold": True, "color": INK})]}
    ])
    banner = fig.rrect(2.86, 3.37, 3.88, 0.18, fill=COBALT_BG, line=None, radius=0.20)
    fig.put(banner, [
        {"runs": [("Same seed · same event step · same pre-event history   |   n = 1,000 paired opps / controller", {"size": 4.8, "bold": True, "color": COBALT})]},
    ])

    opill = fig.rrect(2.86, 3.96, 0.68, 0.44, fill="#F8FAFC", line=COBALT, lw=0.8, radius=0.18)
    fig.put(opill, [
        {"runs": [("Common", {"size": 4.9, "bold": True, "color": INK})]},
        {"runs": [("prefix", {"size": 4.9, "bold": True, "color": INK})]},
    ])

    fig.text(3.75, 3.57, 2.15, 0.125, [
        {"runs": [("Forced Toggle = 5 · shared post-action obs", {"size": 4.8, "bold": True, "color": BRICK})]}
    ])
    fig.line(3.54, 4.10, 3.70, 4.10, color=COBALT, lw=0.85, head=True, head_size="sm")
    fig.open_polyline([(3.20, 4.40), (3.20, 4.84), (3.70, 4.84)], line=SUBTLE, lw=0.75, dash=MSO_LINE_DASH_STYLE.DASH, head=True, head_size="sm")

    arm_rows = [
        (3.70, "00", "(2,2)", "0", "N*", BRICK_LT, BRICK, "fault / no repair"),
        (3.865, "01", "(2,2)", "T*", "N*", BRICK_LT, BRICK, "fault / T* only"),
        (4.03, "10", "(1,1)", "0", "N*", TEAL_LT, TEAL, "fault / L repair"),
        (4.195, "11", "(1,1)", "T*", "N*", TEAL_LT, TEAL, "joint repair"),
        (4.36, "R",  "(1,1)", "T*", "N*", "#E6F4F1", TEAL, "no-fault Toggle ref"),
        (4.71, "N",  "(1,1)", "T*", "N*", "#F1F5F9", SUBTLE, "autonomous ref"),
        (4.875, "Nz", "(1,1)", "0", "N*", "#F1F5F9", SUBTLE, "autonomous T* reset"),
    ]
    fig.line(3.72, 3.71, 3.72, 4.49, color=BRICK_MID, lw=1.1)
    fig.line(3.72, 4.72, 3.72, 5.01, color=SUBTLE, lw=1.0, dash=MSO_LINE_DASH_STYLE.DASH)
    # Indented cleanly past the dashed bracket + generous gap from R!
    fig.text(3.76, 4.555, 2.25, 0.125, [
        {"runs": [("Autonomous non-Toggle · distinct action & obs path", {"size": 4.6, "bold": True, "color": SUBTLE})]}
    ])

    for ry, aid, lv, tv, nv, rfill, lcol, role in arm_rows:
        fig.rect(3.76, ry, 1.98, 0.142, fill=rfill if aid in ("11", "R") else "#F8FAFC", line=RULE_LT, lw=0.35)
        fig.text(3.79, ry, 0.21, 0.142, [{"runs": [(aid, {"size": 5.2, "bold": True, "color": lcol})]}], anchor=MSO_ANCHOR.MIDDLE)
        pL = fig.rrect(4.02, ry + 0.014, 0.29, 0.114, fill=TEAL_LT if lv == "(1,1)" else BRICK_LT, line=TEAL if lv == "(1,1)" else BRICK, lw=0.35, radius=0.25)
        fig.put(pL, [{"runs": [(lv, {"size": 4.3, "bold": True, "color": TEAL if lv == "(1,1)" else BRICK})]}])
        pT = fig.rrect(4.33, ry + 0.014, 0.22, 0.114, fill=PLUM_LT if tv == "T*" else BRICK_LT, line=PLUM if tv == "T*" else BRICK, lw=0.35, radius=0.25)
        fig.put(pT, [{"runs": scripted_runs(tv, 4.3, color=PLUM if tv == "T*" else BRICK, bold=True)}])
        pN = fig.rrect(4.57, ry + 0.014, 0.22, 0.114, fill=COBALT_LT, line=COBALT, lw=0.35, radius=0.25)
        fig.put(pN, [{"runs": scripted_runs(nv, 4.3, color=COBALT, bold=True)}])
        fig.text(4.84, ry, 0.88, 0.142, [{"runs": [(role, {"size": 4.55, "color": INK if aid in ("11", "R") else MUTED})]}], anchor=MSO_ANCHOR.MIDDLE)

    fig.line(5.75, 4.10, 5.91, 4.10, color=COBALT, lw=0.75, head=True, head_size="sm")
    fig.open_polyline([(5.75, 4.85), (5.83, 4.85), (5.83, 4.28), (5.91, 4.28)],
                      line=SUBTLE, lw=0.7, dash=MSO_LINE_DASH_STYLE.DASH, head=True, head_size="sm")

    hpill = fig.rrect(5.93, 3.96, 0.42, 0.44, fill="#F8FAFC", line=COBALT, lw=0.8, radius=0.18)
    fig.put(hpill, [
        {"runs": [("Rollout", {"size": 4.6, "bold": True, "color": INK})]},
        {"runs": [("≤720", {"size": 4.6, "bold": True, "color": COBALT})]},
    ])
    fig.line(6.35, 4.12, 6.49, 3.92, color=TEAL, lw=0.8, head=True, head_size="sm")
    fig.line(6.35, 4.24, 6.49, 4.44, color=BRICK, lw=0.8, head=True, head_size="sm")
    fig.circle(6.56, 3.88, 0.055, fill=TEAL, line=WHITE, lw=0.4)
    fig.check_glyph(6.56, 3.88, s=0.04, color=WHITE, lw=1.0)
    fig.text(6.38, 3.71, 0.38, 0.11, [{"runs": [("Success", {"size": 4.5, "bold": True, "color": TEAL})], "align": PP_ALIGN.CENTER}])
    fig.circle(6.56, 4.48, 0.055, fill=BRICK_LT, line=BRICK, lw=0.75)
    fig.cross_glyph(6.56, 4.48, s=0.025, color=BRICK, lw=0.9)
    fig.text(6.38, 4.56, 0.38, 0.20, [{"runs": [("720* /", {"size": 4.3, "bold": True, "color": BRICK})], "align": PP_ALIGN.CENTER},
                                      {"runs": [("cens.", {"size": 4.3, "color": BRICK})], "align": PP_ALIGN.CENTER}])

    fig.line(3.76, 5.08, 5.74, 5.08, color=SUBTLE, lw=0.6)
    fig.line(4.75, 5.08, 4.75, 5.15, color=SUBTLE, lw=0.6)
    fig.rrect(2.86, 5.16, 3.88, 0.34, fill="#F4F7FA", line=RULE, lw=0.55, radius=0.12)
    fig.line(4.15, 5.20, 4.15, 5.46, color=RULE, lw=0.6)
    fig.line(5.45, 5.20, 5.45, 5.46, color=RULE, lw=0.6)
    fig.text(2.90, 5.18, 1.22, 0.30, [
        {"runs": [("L: 11 vs 01", {"size": 6.0, "bold": True, "color": COBALT})], "align": PP_ALIGN.CENTER},
        {"runs": [("primary ledger repair", {"size": 4.6, "color": MUTED})], "align": PP_ALIGN.CENTER},
    ], anchor=MSO_ANCHOR.MIDDLE)
    fig.text(4.18, 5.18, 1.24, 0.30, [
        {"runs": [("H: 11 vs 10", {"size": 6.0, "bold": True, "color": AMBER})], "align": PP_ALIGN.CENTER},
        {"runs": scripted_runs("added task-hidden T*", 4.6, color=MUTED), "align": PP_ALIGN.CENTER},
    ], anchor=MSO_ANCHOR.MIDDLE)
    fig.text(5.48, 5.18, 1.22, 0.30, [
        {"runs": [("S: Nz vs N", {"size": 6.0, "bold": True, "color": SUBTLE})], "align": PP_ALIGN.CENTER},
        {"runs": [("no-fault control", {"size": 4.6, "color": MUTED})], "align": PP_ALIGN.CENTER},
    ], anchor=MSO_ANCHOR.MIDDLE)

    fig.line(0.08, 5.56, 6.77, 5.56, color=RULE_LT, lw=0.55)
    fig.text(0.08, 5.585, 6.69, 0.18, [
        {"runs": [("Contract boundaries: ", {"size": 4.8, "bold": True, "color": INK}),
                  ("Identical frozen weights and pre-event trajectory per opportunity. Post-action observation is shared exclusively by 00/01/10/11/R; N and Nz execute autonomous actions.", {"size": 4.8, "color": MUTED})]}
    ])

    fig.prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(fig.slide.shapes)} native shapes, {W_IN} x {H_IN} in)")


if __name__ == "__main__":
    build()

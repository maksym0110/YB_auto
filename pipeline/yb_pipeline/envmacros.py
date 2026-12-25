"""(v0.7 R9) Environment macros: reusable gray-white composites made only of the scene plan's primitive types.

A macro turns a few named dimensions into parts in the object's LOCAL frame:

    x  along the object's front, left -> right (as seen from the front)
    y  depth, away from the front (+y = towards the back / the wall)
    z  up; z = 0 is the surface the object stands on (floor, counter top, table top)

Furniture-like macros (counter, stove, table, shelving, chair_back, sideboard, wall_opening, wall, ...) put the
origin at the middle of the FRONT bottom edge; round objects (kettle, bottle, goblet, lamp, jar, pot, plant, ...)
put it at the bottom centre. `expand()` turns one inventory object into a group empty `<id>` (world pose) and its
parts `<id>__<part>` (local poses, parented to the group), with deterministic names, so a scene plan, the builder
and the kit's exporter see ordinary environment objects (box, cylinder, sphere, tapered_box, plane, empty).

Every part carries a `shade` (main, detail, shadow, light): the inventory maps shades to materials, so the same
geometry can be rendered as one grey (R8 look) or with tonal separation (R9-F) without touching the geometry.
Nothing here reads files, images or cameras; placement is `envinventory`.
"""
from __future__ import annotations

import math

PART_SEP = "__"
SHADES = ("main", "detail", "shadow", "light")
MAX_ID = 60 - len(PART_SEP) - 16            # room for the longest part name


class MacroError(ValueError):
    pass


# --------------------------------------------------------------------------------------------------- part helpers
def _r(v, n=5):
    return [round(float(x), n) + 0.0 for x in v]


GAP = 0.003     # inset (m) that keeps two parts from sharing an overlapping face facing the same way (z-fighting)


def box(part, size, loc, rot=(0, 0, 0), shade="main"):
    return {"part": part, "type": "box", "size": _r(size), "location": _r(loc), "rotation_deg": _r(rot, 4), "shade": shade}


def cyl(part, radius, height, loc, rot=(0, 0, 0), segments=16, shade="main"):
    """Blender's cylinder: axis = local z, centred on `loc`."""
    return {"part": part, "type": "cylinder", "radius": round(radius, 5), "height": round(height, 5),
            "segments": int(segments), "location": _r(loc), "rotation_deg": _r(rot, 4), "shade": shade}


def ellipsoid(part, size, loc, rot=(0, 0, 0), segments=16, rings=8, shade="main"):
    return {"part": part, "type": "sphere", "size": _r(size), "segments": int(segments), "rings": int(rings),
            "location": _r(loc), "rotation_deg": _r(rot, 4), "shade": shade}


def tapered(part, size, top_scale, loc, rot=(0, 0, 0), shade="main"):
    return {"part": part, "type": "tapered_box", "size": _r(size), "top_scale": _r(top_scale, 4),
            "location": _r(loc), "rotation_deg": _r(rot, 4), "shade": shade}


def plane(part, size, loc, rot=(0, 0, 0), shade="main"):
    return {"part": part, "type": "plane", "size": _r(size), "location": _r(loc), "rotation_deg": _r(rot, 4), "shade": shade}


# --------------------------------------------------------------------------------------------------- macros
def m_box(p):
    """A plain block (front-bottom-centre origin)."""
    w, d, h = p["width"], p["depth"], p["height"]
    return [box("body", (w, d, h), (0, d / 2, h / 2))]


def m_wall(p):
    """A wall slab; the front face is the visible face (y = 0), thickness goes back."""
    w, h, t = p["width"], p["height"], p["thickness"]
    return [box("slab", (w, t, h), (0, t / 2, h / 2))]


def m_floor(p):
    """A thin floor slab whose TOP is z = 0, extending `depth` in +y from the front edge."""
    w, d, t = p["width"], p["depth"], p["thickness"]
    return [box("slab", (w, d, t), (0, d / 2, -t / 2), shade="shadow")]


def m_counter(p):
    """Base cabinet run: plinth, carcass, top slab with an overhang, door panels with gaps, handles."""
    w, d, h = p["width"], p["depth"], p["height"]
    top, oh, ph, rec = p["top_thickness"], p["overhang"], p["plinth_height"], p["plinth_recess"]
    n, gap, proud = int(p["doors"]), p["door_gap"], p["door_proud"]
    cd = d - oh                                         # carcass depth behind the overhang
    body_h = h - top - ph
    parts = [box("plinth", (w, cd - rec, ph), (0, oh + rec + (cd - rec) / 2, ph / 2), shade="shadow"),
             box("carcass", (w, cd, body_h), (0, oh + cd / 2, ph + body_h / 2)),
             box("top", (w, d, top), (0, d / 2, h - top / 2), shade="light")]
    if n > 0:
        dw = (w - gap * (n + 1)) / n
        dh = body_h - 2 * gap
        for i in range(n):
            x = -w / 2 + gap + dw / 2 + i * (dw + gap)
            parts.append(box(f"door{i + 1}", (dw, proud, dh), (x, oh - proud / 2, ph + gap + dh / 2), shade="detail"))
            if p["handles"]:
                hx = x + (dw / 2 - 0.05) * (1 if i % 2 == 0 else -1)
                parts.append(box(f"handle{i + 1}", (0.015, 0.02, 0.12), (hx, oh - proud - 0.01, ph + gap + dh - 0.1),
                                 shade="shadow"))
    return parts


def m_sideboard(p):
    """Sideboard / low cabinet on legs: body, top, door panels, four legs."""
    w, d, h = p["width"], p["depth"], p["height"]
    leg, top, n, gap = p["leg_height"], p["top_thickness"], int(p["doors"]), p["door_gap"]
    body_h = h - leg - top
    parts = [box("body", (w, d, body_h), (0, d / 2, leg + body_h / 2)),
             box("top", (w + 0.02, d + 0.02, top), (0, d / 2, h - top / 2), shade="light")]
    s = 0.04
    for i, (sx, sy) in enumerate(((-1, 0), (1, 0), (-1, 1), (1, 1))):
        parts.append(box(f"leg{i + 1}", (s, s, leg), (sx * (w / 2 - s), s + sy * (d - 3 * s), leg / 2), shade="shadow"))
    if n > 0:
        dw = (w - gap * (n + 1)) / n
        for i in range(n):
            x = -w / 2 + gap + dw / 2 + i * (dw + gap)
            parts.append(box(f"door{i + 1}", (dw, 0.006, body_h - 2 * gap), (x, -0.003, leg + body_h / 2), shade="detail"))
    return parts


def m_stove(p):
    """Free-standing range: body, cooktop, front lip, backguard with a top rail, knobs on the front panel, oven
    door with a bar handle, burners. Knob x positions are given relative to the body centre."""
    w, d, h = p["width"], p["depth"], p["height"]
    lip, bg_h, bg_d = p["lip_height"], p["backguard_height"], p["backguard_depth"]
    parts = [box("body", (w, d, h - lip), (0, d / 2, (h - lip) / 2)),
             box("lip", (w, 0.03, lip), (0, 0.015, h - lip / 2), shade="light"),
             box("cooktop", (w - 0.04, d - 0.06 - bg_d, 0.012), (0, 0.03 + (d - 0.06 - bg_d) / 2, h - 0.006),
                 shade="shadow")]
    if bg_h > 0:
        parts.append(box("backguard", (w, bg_d, bg_h), (0, d - bg_d / 2, h + bg_h / 2), shade="light"))
        if p["rail"]:
            parts.append(cyl("rail", 0.012, w, (0, d - bg_d - 0.015, h + bg_h - 0.015), rot=(0, 90, 0), shade="detail"))
    kr, kz = p["knob_radius"], (p["knob_z"] if p["knob_z"] is not None else h - p["knob_drop"])
    for i, kx in enumerate(p["knob_x"]):
        parts.append(cyl(f"knob{i + 1}", kr, p["knob_depth"], (kx, -p["knob_depth"] / 2, kz), rot=(90, 0, 0),
                         segments=16, shade="shadow"))
    if p["oven_door"]:
        z0, z1 = p["oven_door"]
        parts.append(box("oven_door", (w - 0.06, 0.012, z1 - z0), (0, -0.006, (z0 + z1) / 2), shade="detail"))
        parts.append(cyl("oven_handle", 0.012, w - 0.16, (0, -0.045, z1 - 0.05), rot=(0, 90, 0), shade="light"))
    nb = int(p["burners"])
    if nb:
        cols = 2 if nb >= 2 else 1
        rows = math.ceil(nb / cols)
        usable_d = d - 0.06 - bg_d
        for i in range(nb):
            cx = (-1 if i % cols == 0 else 1) * w / 4 if cols == 2 else 0
            cy = 0.03 + usable_d * (0.3 + 0.4 * (i // cols) / max(rows - 1, 1)) if rows > 1 else 0.03 + usable_d / 2
            parts.append(cyl(f"burner{i + 1}", p["burner_radius"], 0.02, (cx, cy, h + 0.01), segments=20, shade="shadow"))
    return parts


def m_chair_back(p):
    """Chair seen from behind / the side: top rail, two back posts down to the floor, seat, two front legs.
    `seat_side` = 1 puts the seat behind the back (+y), -1 in front (-y)."""
    w, top = p["width"], p["rail_height"]
    rt, rd, post = p["rail_thickness"], p["rail_depth"], p["post_size"]
    seat_z, sd, side = p["seat_height"], p["seat_depth"], (1 if p["seat_side"] >= 0 else -1)
    parts = [box("top_rail", (w, rd, rt), (0, rd / 2, top - rt / 2), shade="detail")]
    for i, sx in enumerate((-1, 1)):
        parts.append(box(f"post{i + 1}", (post, post, top - rt), (sx * (w / 2 - post / 2), rd / 2, (top - rt) / 2)))
    if p["with_seat"]:
        parts.append(box("seat", (w - 2 * GAP, sd, 0.04), (0, rd / 2 + side * sd / 2, seat_z - 0.02), shade="light"))
        for i, sx in enumerate((-1, 1)):
            parts.append(box(f"leg{i + 1}", (post, post, seat_z - 0.04),
                             (sx * (w / 2 - post / 2), rd / 2 + side * (sd - post / 2), (seat_z - 0.04) / 2)))
    for i in range(int(p["slats"])):
        x = -w / 2 + post + (i + 1) * (w - 2 * post) / (int(p["slats"]) + 1)
        sh = (top - rt) - (seat_z + 0.05)
        parts.append(box(f"slat{i + 1}", (0.03, 0.015, sh), (x, rd / 2, seat_z + 0.05 + sh / 2)))
    return parts


def m_table(p):
    w, d, h, t, leg, inset = p["width"], p["depth"], p["height"], p["top_thickness"], p["leg_size"], p["leg_inset"]
    parts = [box("top", (w, d, t), (0, d / 2, h - t / 2), shade="light")]
    if p["apron"] > 0:
        parts.append(box("apron", (w - 2 * inset - 2 * GAP, d - 2 * inset - 2 * GAP, p["apron"]),
                         (0, d / 2, h - t - GAP - p["apron"] / 2), shade="shadow"))
    for i, (sx, sy) in enumerate(((-1, 0), (1, 0), (-1, 1), (1, 1))):
        parts.append(box(f"leg{i + 1}", (leg, leg, h - t),
                         (sx * (w / 2 - inset - leg / 2), inset + leg / 2 + sy * (d - 2 * inset - leg), (h - t) / 2)))
    return parts


def m_shelving(p):
    """Wall shelving. `boards` = heights (relative to the origin) of the BOTTOM of each shelf's front: the bottom of
    its front band when `front_band` > board thickness (a fascia whose top is flush with the board top), else the
    board's underside. Posts at x positions span the boards and reach `post_down` below the lowest one; optional
    back panel."""
    w, d, t, fb = p["width"], p["depth"], p["board_thickness"], p["front_band"]
    zs = sorted(p["boards"])
    band = fb > t
    parts = []
    tops = []
    y0 = 0.02 if band else 0.0                     # the board starts behind the band (no coplanar faces)
    y1 = d - 0.01 if p["back_panel"] else d         # and ends at the back panel
    for i, z in enumerate(zs):
        top = z + (fb if band else t)
        tops.append(top)
        parts.append(box(f"board{i + 1}", (w, y1 - y0, t), (0, (y0 + y1) / 2, top - t / 2), shade="light"))
        if band:
            parts.append(box(f"band{i + 1}", (w, 0.02, fb), (0, 0.01, z + fb / 2), shade="detail"))
    if zs and p["posts"]:                           # posts a little behind the band front and below the top
        z0, z1 = zs[0] - p["post_down"], tops[-1] - GAP
        for j, x in enumerate(p["posts"]):
            parts.append(box(f"post{j + 1}", (p["post_width"], 0.03, z1 - z0), (x, GAP + 0.015, (z0 + z1) / 2),
                             shade="detail"))
    if zs and p["back_panel"]:
        parts.append(box("back", (w, 0.01, tops[-1] - zs[0]), (0, d - 0.005, (zs[0] + tops[-1]) / 2), shade="shadow"))
    return parts


def m_framed_photo(p):
    """Framed photograph standing on a surface, leaning back by `lean_deg`: frame, inset picture, stand."""
    w, h, d, fr, lean = p["width"], p["height"], p["depth"], p["frame"], p["lean_deg"]
    a = math.radians(lean)
    cz, cy = h / 2 * math.cos(a), h / 2 * math.sin(a)
    parts = [box("frame", (w, d, h), (0, d / 2 + cy, cz), rot=(-lean, 0, 0), shade="detail"),
             box("picture", (w - 2 * fr, 0.004, h - 2 * fr), (0, cy - 0.002 - math.cos(a) * 0.0, cz), rot=(-lean, 0, 0),
                 shade="shadow")]
    if p["stand"]:
        parts.append(box("stand", (0.03, 0.01, h * 0.55), (0, d + h * 0.3 * math.sin(a) + 0.06, h * 0.27), rot=(20, 0, 0),
                         shade="shadow"))
    return parts


def m_kettle(p):
    """Stovetop kettle: base ring, ellipsoid body, lid, knob, an arched handle (two uprights and a grip) and a
    tapered spout on the +x side (or -x with spout_side = -1)."""
    bd, bh = p["body_diameter"], p["body_height"]
    side = 1 if p["spout_side"] >= 0 else -1
    parts = [cyl("base", bd * 0.42, 0.012, (0, 0, 0.006), segments=24, shade="shadow"),
             ellipsoid("body", (bd, bd, bh * 1.1), (0, 0, 0.012 + bh * 0.5), segments=24, rings=12),
             cyl("lid", p["lid_diameter"] / 2, p["lid_height"], (0, 0, 0.012 + bh * 1.0 + p["lid_height"] / 2 - 0.01),
                 segments=20, shade="detail"),
             ellipsoid("knob", (0.03, 0.03, 0.025), (0, 0, 0.012 + bh + p["lid_height"] + 0.005), segments=12, rings=6,
                       shade="shadow")]
    hh, hw = p["handle_height"], p["handle_width"]
    zt = 0.012 + bh + hh
    for i, sx in enumerate((-1, 1)):
        zb = 0.012 + bh * 0.85
        parts.append(box(f"handle_post{i + 1}", (0.015, 0.015, zt - zb), (sx * hw / 2, 0, (zb + zt) / 2), shade="shadow"))
    parts.append(box("handle_grip", (hw + 0.015 + 2 * GAP, 0.025, 0.025), (0, 0, zt), shade="shadow"))
    sl, ang = p["spout_length"], p["spout_angle_deg"]
    a = math.radians(ang)
    sx = side * (bd / 2 + sl / 2 * math.cos(a) - 0.01)
    sz = 0.012 + bh * 0.45 + sl / 2 * math.sin(a)
    parts.append(tapered("spout", (0.04, 0.04, sl), (0.45, 0.45), (sx, 0, sz), rot=(0, side * (90 - ang), 0), shade="detail"))
    return parts


def m_bottle(p):
    d, h = p["diameter"], p["height"]
    sh = p["shoulder"] * h
    nd, nh = p["neck_diameter"], p["neck"] * h
    body_h = sh
    shoulder_h = h - body_h - nh
    return [cyl("body", d / 2, body_h, (0, 0, body_h / 2), segments=20),
            ellipsoid("shoulder", (d, d, max(shoulder_h, 0.01) * 2), (0, 0, body_h), segments=20, rings=8),
            cyl("neck", nd / 2, nh, (0, 0, h - nh / 2), segments=16, shade="detail")]


def m_goblet(p):
    cd, h = p["cup_diameter"], p["height"]
    ch = p["cup"] * h
    stem = h - ch - 0.012
    return [cyl("foot", p["foot_diameter"] / 2, 0.012, (0, 0, 0.006), segments=20, shade="detail"),
            cyl("stem", p["stem_diameter"] / 2, stem, (0, 0, 0.012 + stem / 2), segments=12, shade="detail"),
            ellipsoid("cup", (cd, cd, ch * 1.6), (0, 0, h - ch * 0.8), segments=20, rings=10)]


def m_jar(p):
    d, h = p["diameter"], p["height"]
    parts = [cyl("body", d / 2, h, (0, 0, h / 2), segments=20)]
    if p["lid"]:
        parts.append(cyl("lid", d / 2 * 0.9, max(h * 0.08, 0.01), (0, 0, h + max(h * 0.08, 0.01) / 2), segments=20,
                         shade="detail"))
    return parts


def m_bowl(p):
    d, h = p["diameter"], p["height"]
    return [ellipsoid("bowl", (d, d, h * 2), (0, 0, h * 0.5), segments=24, rings=8),
            cyl("foot", d * 0.25, h * 0.15, (0, 0, h * 0.075), segments=16, shade="shadow")]


def m_pot(p):
    """Hanging pot / pan: body cylinder, rim, side handle; hung by a cord of `hang` metres above its top.
    The origin is the bottom centre."""
    d, h = p["diameter"], p["height"]
    parts = [cyl("body", d / 2, h, (0, 0, h / 2), segments=20),
             cyl("rim", d / 2 * 1.04, 0.012, (0, 0, h - 0.006), segments=20, shade="light"),
             box("handle", (p["handle_length"], 0.025, 0.02), (d / 2 + p["handle_length"] / 2, 0, h * 0.8), shade="shadow")]
    if p["hang"] > 0:
        parts.append(cyl("cord", 0.004, p["hang"], (0, 0, h + p["hang"] / 2), segments=6, shade="shadow"))
    return parts


def m_candle(p):
    return [cyl("plate", p["plate_diameter"] / 2, 0.012, (0, 0, 0.006), segments=20, shade="light"),
            cyl("candle", p["candle_diameter"] / 2, p["candle_height"], (0, 0, 0.012 + p["candle_height"] / 2), segments=16)]


def m_telephone(p):
    w, d, h = p["width"], p["depth"], p["height"]
    return [tapered("base", (w, d, h * 0.7), (0.85, 0.7), (0, d / 2, h * 0.35)),
            box("handset", (w * 1.05, 0.05, 0.05), (0, d * 0.35, h * 0.7 + 0.025), shade="detail")]


def m_lamp(p):
    bh, sh = p["base_height"], p["stem_height"]
    zs = bh + sh
    return [cyl("base", p["base_diameter"] / 2, bh, (0, 0, bh / 2), segments=20, shade="detail"),
            cyl("stem", p["stem_diameter"] / 2, sh, (0, 0, bh + sh / 2), segments=12, shade="detail"),
            tapered("shade", (p["shade_bottom"], p["shade_bottom"], p["shade_height"]),
                    (p["shade_top"] / p["shade_bottom"],) * 2, (0, 0, zs + p["shade_height"] / 2 - 0.03), shade="light")]


def m_plant(p):
    """Pot plus foliage made of one main ellipsoid and up to four offset clumps (sizes relative to the main one)."""
    pd, ph = p["pot_diameter"], p["pot_height"]
    fw, fh = p["foliage_width"], p["foliage_height"]
    parts = [cyl("pot", pd / 2, ph, (0, 0, ph / 2), segments=20, shade="detail")]
    zc = ph + fh / 2
    parts.append(ellipsoid("foliage", (fw, fw * p["foliage_depth_ratio"], fh), (0, 0, zc), segments=16, rings=10))
    for i, (dx, dz, s) in enumerate(p["clumps"][:4]):
        parts.append(ellipsoid(f"clump{i + 1}", (fw * s, fw * s * p["foliage_depth_ratio"], fh * s),
                               (dx * fw, 0, zc + dz * fh), segments=16, rings=8))
    return parts


def m_upholstered_back(p):
    """Sofa / armchair back seen from behind: a block with a rounded top roll."""
    w, h, d = p["width"], p["height"], p["depth"]
    roll = min(d, 0.25) / 2
    return [box("back", (w, d, h - roll), (0, d / 2, (h - roll) / 2)),
            cyl("roll", roll, w, (0, d / 2, h - roll), rot=(0, 90, 0), segments=20, shade="light")]


def m_wall_opening(p):
    """A wall with a rectangular opening (doorway / pass-through) that has real depth: wall pieces left, right and
    above the opening, a recess (back wall and two side walls), and a casing (two jambs and a head) proud of the
    wall. Opening x positions are relative to the wall centre; the recess goes back from the wall's front face."""
    w, h, t = p["width"], p["height"], p["thickness"]
    x0, x1, oh = p["opening_x0"], p["opening_x1"], p["opening_height"]
    rd, cw, cp = p["recess_depth"], p["casing_width"], p["casing_proud"]
    if not (-w / 2 < x0 < x1 < w / 2) or not (0 < oh < h):
        raise MacroError("wall_opening: need -width/2 < opening_x0 < opening_x1 < width/2 and 0 < opening_height < height")
    if rd <= t:
        raise MacroError("wall_opening: recess_depth must exceed the wall thickness")
    parts = []
    lw, rw = x0 + w / 2, w / 2 - x1
    parts.append(box("wall_left", (lw, t, h), (-w / 2 + lw / 2, t / 2, h / 2)))
    parts.append(box("wall_right", (rw, t, h), (x1 + rw / 2, t / 2, h / 2)))
    parts.append(box("wall_head", (x1 - x0, t, h - oh), ((x0 + x1) / 2, t / 2, oh + (h - oh) / 2)))
    ow = x1 - x0
    parts.append(box("recess_back", (ow + 2 * t, t, oh), ((x0 + x1) / 2, rd + t / 2, oh / 2), shade="shadow"))
    for i, x in enumerate((x0 - t / 2, x1 + t / 2)):   # behind the wall pieces (their ends line the opening)
        parts.append(box(f"recess_side{i + 1}", (t, rd - t, oh), (x, (t + rd) / 2, oh / 2), shade="shadow"))
    if cw > 0:                                          # jambs up to the head; the head spans both jambs
        for i, x in enumerate((x0 - cw / 2, x1 + cw / 2)):
            parts.append(box(f"jamb{i + 1}", (cw, cp, oh), (x, -cp / 2, oh / 2), shade="light"))
        parts.append(box("casing_head", (ow + 2 * cw, cp, cw), ((x0 + x1) / 2, -cp / 2, oh + cw / 2), shade="light"))
    return parts


# name: (function, defaults, required, anchor, default kind)
MACROS = {
    "box": (m_box, {}, ("width", "depth", "height"), "front", "object"),
    "wall": (m_wall, {"thickness": 0.10}, ("width", "height"), "front", "wall"),
    "floor": (m_floor, {"thickness": 0.02}, ("width", "depth"), "front", "floor"),
    "counter": (m_counter, {"top_thickness": 0.04, "overhang": 0.02, "plinth_height": 0.10, "plinth_recess": 0.06,
                            "doors": 2, "door_gap": 0.006, "door_proud": 0.008, "handles": True},
                ("width", "depth", "height"), "front", "furniture"),
    "sideboard": (m_sideboard, {"leg_height": 0.12, "top_thickness": 0.03, "doors": 3, "door_gap": 0.008},
                  ("width", "depth", "height"), "front", "furniture"),
    "stove": (m_stove, {"lip_height": 0.04, "backguard_height": 0.10, "backguard_depth": 0.05, "rail": True,
                        "knob_radius": 0.027, "knob_depth": 0.03, "knob_drop": 0.10, "knob_z": None, "knob_x": [],
                        "oven_door": None, "burners": 4, "burner_radius": 0.07},
              ("width", "depth", "height"), "front", "furniture"),
    "chair_back": (m_chair_back, {"rail_thickness": 0.05, "rail_depth": 0.035, "post_size": 0.035,
                                  "seat_height": 0.45, "seat_depth": 0.42, "seat_side": 1, "with_seat": True, "slats": 0},
                   ("width", "rail_height"), "front", "furniture"),
    "table": (m_table, {"top_thickness": 0.03, "leg_size": 0.05, "leg_inset": 0.04, "apron": 0.08},
              ("width", "depth", "height"), "front", "furniture"),
    "shelving": (m_shelving, {"board_thickness": 0.025, "front_band": 0.0, "posts": [], "post_width": 0.03,
                              "post_down": 0.0, "back_panel": False}, ("width", "depth", "boards"), "front", "furniture"),
    "framed_photo": (m_framed_photo, {"depth": 0.02, "frame": 0.02, "lean_deg": 12.0, "stand": True},
                     ("width", "height"), "front", "object"),
    "kettle": (m_kettle, {"lid_diameter": 0.10, "lid_height": 0.03, "handle_height": 0.09, "handle_width": 0.12,
                          "spout_length": 0.11, "spout_angle_deg": 40.0, "spout_side": 1},
               ("body_diameter", "body_height"), "center", "object"),
    "bottle": (m_bottle, {"shoulder": 0.62, "neck_diameter": 0.03, "neck": 0.25}, ("diameter", "height"), "center", "object"),
    "goblet": (m_goblet, {"cup": 0.5, "stem_diameter": 0.015, "foot_diameter": 0.07},
               ("cup_diameter", "height"), "center", "object"),
    "jar": (m_jar, {"lid": True}, ("diameter", "height"), "center", "object"),
    "bowl": (m_bowl, {}, ("diameter", "height"), "center", "object"),
    "pot": (m_pot, {"handle_length": 0.12, "hang": 0.0}, ("diameter", "height"), "center", "object"),
    "candle": (m_candle, {"plate_diameter": 0.12, "candle_diameter": 0.03}, ("candle_height",), "center", "object"),
    "telephone": (m_telephone, {}, ("width", "depth", "height"), "front", "object"),
    "lamp": (m_lamp, {"base_diameter": 0.14, "base_height": 0.03, "stem_diameter": 0.025, "shade_top": 0.22},
             ("stem_height", "shade_bottom", "shade_height"), "center", "object"),
    "plant": (m_plant, {"foliage_depth_ratio": 0.8, "clumps": []},
              ("pot_diameter", "pot_height", "foliage_width", "foliage_height"), "center", "object"),
    "upholstered_back": (m_upholstered_back, {}, ("width", "height", "depth"), "front", "furniture"),
    "wall_opening": (m_wall_opening, {"thickness": 0.10, "casing_width": 0.07, "casing_proud": 0.02},
                     ("width", "height", "opening_x0", "opening_x1", "opening_height", "recess_depth"), "front", "wall"),
}
# parameters that are not lengths in metres (no positivity rule)
_NON_LENGTH = {"doors", "handles", "rail", "knob_x", "knob_z", "oven_door", "burners", "seat_side", "with_seat", "slats",
               "boards", "posts", "back_panel", "lean_deg", "stand", "spout_side", "spout_angle_deg", "shoulder",
               "neck", "cup", "lid", "clumps", "foliage_depth_ratio", "opening_x0", "opening_x1"}
# lengths that may be zero (an absent cord, band, apron, backguard, casing, recess, overhang)
_NON_NEGATIVE = {"hang", "front_band", "post_down", "apron", "backguard_height", "casing_width", "casing_proud", "plinth_recess",
                 "overhang"}


def macro_names() -> list[str]:
    return sorted(MACROS)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def resolve_params(macro: str, params: dict) -> dict:
    """Defaults + given parameters, checked: known names, finite numbers, positive lengths (<= 50 m)."""
    if macro not in MACROS:
        raise MacroError(f"unknown macro {macro!r}; known: {macro_names()}")
    _, defaults, required, _, _ = MACROS[macro]
    unknown = sorted(set(params) - set(defaults) - set(required))
    if unknown:
        raise MacroError(f"{macro}: unknown parameters {unknown}")
    missing = [k for k in required if k not in params]
    if missing:
        raise MacroError(f"{macro}: missing parameters {missing}")
    out = {**defaults, **params}
    for k, v in out.items():
        if k in _NON_LENGTH:
            vals = v if isinstance(v, list) else ([] if v is None or isinstance(v, bool) else [v])
            flat = []
            for x in vals:
                flat.extend(x if isinstance(x, list) else [x])
            if not all(_finite(x) for x in flat):
                raise MacroError(f"{macro}.{k}: must be finite numbers")
            continue
        lo_ok = (v >= 0) if k in _NON_NEGATIVE else (v > 0)
        if not _finite(v) or not lo_ok or v > 50:
            rule = "0 <=" if k in _NON_NEGATIVE else "0 <"
            raise MacroError(f"{macro}.{k}: must be a length in metres, {rule} {k} <= 50 (got {v!r})")
    return out


def parts(macro: str, params: dict) -> list[dict]:
    """The parts of a macro in its local frame (validated, deterministic order and names)."""
    p = resolve_params(macro, params)
    out = MACROS[macro][0](p)
    seen = set()
    for q in out:
        if q["part"] in seen:
            raise MacroError(f"{macro}: duplicate part {q['part']}")
        seen.add(q["part"])
        for k in ("size", "location", "rotation_deg"):
            if k in q and not all(_finite(x) for x in q[k]):
                raise MacroError(f"{macro}.{q['part']}: non-finite {k}")
        for k in ("size",):
            if k in q and min(q[k]) <= 0:
                raise MacroError(f"{macro}.{q['part']}: non-positive size {q[k]} (check the parameters)")
        for k in ("radius", "height"):
            if k in q and q[k] <= 0:
                raise MacroError(f"{macro}.{q['part']}: non-positive {k} (check the parameters)")
        if q["type"] == "sphere" and (q["segments"] % 4 or q["rings"] % 2):
            # a vertex on each of +-x, +-y (segments % 4 == 0) and an equator ring (even rings): the mesh's bounds
            # are then exactly the declared size (R9: 14-segment clumps came out 2.5 % short in y)
            raise MacroError(f"{macro}.{q['part']}: sphere segments must be a multiple of 4 and rings even")
    return out


def anchor(macro: str) -> str:
    return MACROS[macro][3]


def expand(obj: dict, *, location, yaw_deg: float, parent: str | None, shade_materials: dict, material: str,
           status: str, evidence: str, tags=None, kind=None, label=None) -> list[dict]:
    """One inventory object -> scene-plan environment entries: the group empty `<id>` at the world pose, then its
    parts `<id>__<part>` in local coordinates (parented to the group)."""
    oid = obj["id"]
    if len(oid) > MAX_ID:
        raise MacroError(f"object id {oid!r} is longer than {MAX_ID} characters")
    macro = obj["macro"]
    ps = parts(macro, obj.get("params") or {})
    group = {"name": oid, "type": "empty", "kind": kind or MACROS[macro][4], "label": label or obj.get("label"),
             "location": _r(location), "rotation_deg": [0.0, 0.0, round(float(yaw_deg), 4)], "status": status,
             "evidence": evidence[:600]}
    if parent:
        group["parent"] = parent
    if tags:
        group["tags"] = list(tags)
    items = [group]
    over = obj.get("part_materials") or {}
    for q in ps:
        e = {k: v for k, v in q.items() if k not in ("part", "shade")}
        e["name"] = f"{oid}{PART_SEP}{q['part']}"
        e["kind"] = group["kind"] if group["kind"] != "group" else "object"
        e["label"] = f"{macro} {q['part']}"
        e["parent"] = oid
        e["material"] = over.get(q["part"]) or shade_materials.get(q["shade"]) or material
        e["status"] = status
        e["evidence"] = f"part '{q['part']}' of {oid} ({macro} macro, shade {q['shade']})"
        if tags:
            e["tags"] = list(tags)
        items.append(e)
    return items

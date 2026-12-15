"""photokit_scenes: whole surroundings and common subjects in one call, built on photokit.

Preloaded into every scene script next to photokit (blender_runner.py; mounted read-only at
/opt/photokit_scenes.py in the sandbox). Everything is procedural (bmesh / data API, numpy), deterministic
for a seed, and fast. Convention: Z up, metres, headings in degrees (0 = facing +X, 90 = facing +Y).
"""
from __future__ import annotations

import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import photokit as pk

__all__ = ["street", "room", "terrain", "forest", "studio", "car", "dog", "person", "water", "fog", "glazing", "truss",
           "cable"]

CREATURE_STYLE = "v4"   # set by the runner from the harness option kit.creatures: "v4" (original) or "real"

CAR_COLOURS = ["#e8e8e6", "#d9d9d7", "#1c1d1f", "#2b2d30", "#9a9ea3", "#6d7176", "#7d1a1a", "#1f3557", "#3a4a3a",
               "#b8ad98", "#5a2a1e", "#c9c6bf"]


# ----------------------------------------------------------------------------- building blocks
def _multi_box(name, boxes, mat_, bevel=0.0):
    """One mesh object made of many boxes: boxes = [((x, y, z), (sx, sy, sz), heading_deg), ...] (centres)."""
    bm = bmesh.new()
    for loc, size, heading in boxes:
        m = Matrix.LocRotScale(Vector(loc), Euler((0, 0, math.radians(heading))), Vector(size))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = pk._link(bpy.data.objects.new(name, me))
    if mat_ is not None:
        me.materials.append(mat_)
    if bevel:
        pk._bevel(o, bevel)
    return o


def _two_tone(name, color_low, color_high, split):
    """Car cabin: tinted glass below the roof line, paint above. The cabin is an extrude() rotated (90, 0, 0), so
    height is the object's local Y."""
    m = pk.mat(name, color_high, "car_paint")
    nt = m.node_tree
    T = pk._NT(nt)
    b = nt.nodes["Principled BSDF"]
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(T.node("ShaderNodeTexCoord").outputs["Object"], sep.inputs[0])
    f = T.maprange(sep.outputs["Y"], split - 0.005, split + 0.005, 0, 1)
    old = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else pk.rgb(color_high)
    T.link(T.mix(f, pk.rgb(color_low), old), b.inputs["Base Color"])
    T.link(T.math("ADD", T.math("MULTIPLY", f, 0.3), 0.03), b.inputs["Roughness"])
    return m


def _window_grid(name, x0, x1, z0, z1, y_face, normal_sign, heading, origin, glass, frame, floor_h=3.0,
                 win_w=1.2, win_h=1.5, spacing=2.6, ground_floor="shop", rng=None):
    """Glass panes, frames and sills on a facade plane (local x along the facade, y_face = facade offset)."""
    rng = rng or random.Random(0)
    panes, frames = [], []
    ca, sa = math.cos(math.radians(heading)), math.sin(math.radians(heading))

    def world(lx, ly, lz):
        return (origin[0] + lx * ca - ly * sa, origin[1] + lx * sa + ly * ca, origin[2] + lz)

    n_floors = max(1, int((z1 - z0) // floor_h))
    n_cols = max(1, int((x1 - x0 - 1.0) // spacing))
    xs = [x0 + (x1 - x0) * (i + 0.5) / n_cols for i in range(n_cols)]
    for f in range(n_floors):
        zc = z0 + f * floor_h + 0.55 * floor_h
        shop = f == 0 and ground_floor == "shop"
        for xc in (xs if not shop else [x0 + (x1 - x0) * (i + 0.5) / max(1, n_cols // 2) for i in range(max(1, n_cols // 2))]):
            w = (x1 - x0) / max(1, n_cols // 2) * 0.8 if shop else win_w
            h = 2.4 if shop else win_h
            z = z0 + 1.3 if shop else zc
            if not shop and rng.random() < 0.06:          # an odd bricked-up or missing window
                continue
            d = 0.03
            panes.append((world(xc, y_face + normal_sign * 0.01, z), (w, d, h), heading))
            for (dx, dz, sx, sz) in ((0, h / 2 + 0.04, w + 0.16, 0.08), (0, -h / 2 - 0.05, w + 0.3, 0.1),
                                     (w / 2 + 0.04, 0, 0.08, h + 0.08), (-w / 2 - 0.04, 0, 0.08, h + 0.08)):
                frames.append((world(xc + dx, y_face + normal_sign * 0.04, z + dz), (sx, 0.1, sz), heading))
    objs = []
    if panes:
        objs.append(_multi_box(f"{name}_windows", panes, glass))
    if frames:
        objs.append(_multi_box(f"{name}_window_frames", frames, frame))
    return objs


# ----------------------------------------------------------------------------- vehicles
_CAR_DIMS = {   # length, width, height, wheel radius, cabin start/end (fraction of length), belt line (fraction of height)
    "sedan": (4.6, 1.8, 1.45, 0.32, 0.28, 0.78, 0.55),
    "hatchback": (4.0, 1.75, 1.5, 0.31, 0.25, 0.92, 0.55),
    "suv": (4.7, 1.9, 1.75, 0.36, 0.22, 0.92, 0.58),
    "van": (5.0, 2.0, 2.0, 0.34, 0.12, 0.97, 0.5),
    "pickup": (5.3, 1.9, 1.8, 0.37, 0.25, 0.55, 0.58),
}


def car(name, loc=(0, 0, 0), heading=0.0, color=None, kind="sedan", seed=0, dirt=1.0):
    """A parked car (kind sedan, hatchback, suv, van or pickup) standing on the ground at loc, nose towards
    `heading`. Returns the body object (parts: name_body, name_cabin, name_wheels, name_lights)."""
    rng = random.Random(seed)
    L, W, H, R, c0, c1, belt = _CAR_DIMS.get(kind, _CAR_DIMS["sedan"])
    color = color or rng.choice(CAR_COLOURS)
    paint = pk.mat(f"{name}_paint", color, "car_paint", wear=dirt)
    x0, x1 = -L / 2, L / 2
    zb, zt = 0.18, H * belt
    body_outline = [(x0, zb + 0.1), (x0 + 0.05, zb), (x1 - 0.05, zb), (x1, zb + 0.12), (x1, zt - 0.12),
                    (x1 - 0.35, zt), (x0 + 0.2, zt), (x0, zt - 0.1)]
    body = pk.extrude(f"{name}_body", body_outline, W, (0, 0, 0), (90, 0, 0), mat=paint, bevel=0.04)
    cx0, cx1 = x0 + c0 * L, x0 + c1 * L
    slope = 0.45 if kind in ("sedan", "hatchback", "suv") else 0.15
    cab_outline = [(cx0, zt - 0.02), (cx1, zt - 0.02), (cx1 - slope * 0.6, H), (cx0 + slope, H)]
    if kind in ("hatchback", "suv", "van"):
        cab_outline = [(cx0, zt - 0.02), (cx1, zt - 0.02), (cx1 - 0.08, H), (cx0 + slope, H)]
    cabin_mat = _two_tone(f"{name}_cabin", "#151a1e", color, H - 0.1)
    cabin = pk.extrude(f"{name}_cabin", cab_outline, W * 0.86, (0, 0, 0), (90, 0, 0), mat=cabin_mat, bevel=0.04)
    tyre, rim = pk.mat(f"{name}_tyre", "#1b1b1b", "rubber", wear=dirt), pk.mat(f"{name}_rim", "#8a8d90", "metal", rough=0.35)
    wheels = []
    for wx in (x0 + 0.8, x1 - 0.85):
        for sy in (-1, 1):
            wheels.append(pk.cylinder(f"{name}_tyre_{len(wheels)}", R, 0.22, (wx, sy * (W / 2 - 0.08), R), (90, 0, 0),
                                      mat=tyre, segments=32, bevel=0.03))
            wheels.append(pk.cylinder(f"{name}_rim_{len(wheels)}", R * 0.62, 0.23, (wx, sy * (W / 2 - 0.08), R), (90, 0, 0),
                                      mat=rim, segments=24, bevel=0.005))
    lamp_w = pk.mat(f"{name}_headlight", "#e8e6dc", "glass")
    lamp_r = pk.mat(f"{name}_taillight", "#8a1010", "plastic", rough=0.2)
    lights = [pk.box(f"{name}_headlight_{s}", (0.05, 0.32, 0.12), (x1 + 0.005, s * (W / 2 - 0.3), zt - 0.2), mat=lamp_w)
              for s in (-1, 1)]
    lights += [pk.box(f"{name}_taillight_{s}", (0.05, 0.3, 0.12), (x0 - 0.005, s * (W / 2 - 0.25), zt - 0.18), mat=lamp_r)
               for s in (-1, 1)]
    bumper = pk.mat(f"{name}_bumper", "#202122", "plastic", rough=0.6, wear=dirt)
    parts = [body, cabin] + wheels + lights
    parts.append(pk.box(f"{name}_bumper_f", (0.12, W * 0.98, 0.2), (x1 + 0.02, 0, zb + 0.15), mat=bumper))
    parts.append(pk.box(f"{name}_bumper_r", (0.12, W * 0.98, 0.2), (x0 - 0.02, 0, zb + 0.15), mat=bumper))
    root = bpy.data.objects.new(name, None)
    pk._link(root)
    root.location = tuple(loc)
    root.rotation_euler = (0, 0, math.radians(heading))
    for p in parts:
        p.parent = root
    return root


# ----------------------------------------------------------------------------- street
def street(center=(0, 0), heading=0.0, length=160.0, road_width=7.5, sidewalk=3.0, kind="town", sides="both",
           cars=6, trees=8, lamps=True, poles=True, snow=0.0, seed=0, name="street"):
    """A complete street through `center` along `heading` (0 = along +X): asphalt with markings, kerbs, sidewalks,
    building facades with windows on both sides (kind town, city or suburb), street lamps, utility poles with
    wires, parked cars and trees. snow 0-1 adds snow on the ground and kerbside piles. Leave the road clear where
    the caption's subject stands. Returns a dict of the parts."""
    rng = random.Random(seed)
    ca, sa = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    cx, cy = center

    def W(lx, ly, lz=0.0):                       # street-local -> world
        return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca, lz)

    out = {}
    asphalt = pk.mat(f"{name}_asphalt", "#3b3b3a", "asphalt", wear=1.3)
    out["road"] = pk.plane(f"{name}_road", (length, road_width), W(0, 0, 0.002), (0, 0, heading), mat=asphalt)
    paint = pk.mat(f"{name}_road_paint", "#d8d5c8", "paint", wear=1.6)
    dashes = [(W(x, 0, 0.004), (3.0, 0.12, 0.004), heading) for x in np.arange(-length / 2 + 2, length / 2 - 2, 9.0)]
    dashes += [(W(0, s * (road_width / 2 - 0.25), 0.004), (length, 0.1, 0.004), heading) for s in (-1, 1)]
    out["markings"] = _multi_box(f"{name}_markings", dashes, paint)
    kerb = pk.mat(f"{name}_kerb", "#9a978f", "concrete")
    walk = pk.mat(f"{name}_sidewalk", "#a8a49b", "tile", scale=0.6, wear=1.4)
    side_list = (-1, 1) if sides == "both" else ((1,) if sides in ("left", "+") else (-1,))
    k, w = [], []
    for s in (-1, 1):
        k.append((W(0, s * (road_width / 2 + 0.1), 0.075), (length, 0.2, 0.15), heading))
        w.append((W(0, s * (road_width / 2 + 0.2 + sidewalk / 2), 0.07), (length, sidewalk, 0.14), heading))
    out["kerbs"] = _multi_box(f"{name}_kerbs", k, kerb, bevel=0.02)
    out["sidewalks"] = _multi_box(f"{name}_sidewalks", w, walk)
    # buildings
    facade_kinds = {"town": [("#8b4a36", "brick"), ("#a35a40", "brick"), ("#cfc6b4", "paint"), ("#b9a891", "paint"),
                             ("#8e8a82", "concrete"), ("#d8d0c0", "paint")],
                    "city": [("#8e8a82", "concrete"), ("#a7a39b", "concrete"), ("#6e4436", "brick"), ("#c9c2b4", "stone")],
                    "suburb": [("#e2dccf", "paint"), ("#c9b99a", "paint"), ("#9a6a4a", "brick"), ("#d4d8d6", "paint")]}[kind]
    hmin, hmax = {"town": (7, 14), "city": (16, 45), "suburb": (5, 7)}[kind]
    glass = pk.mat(f"{name}_window_glass", "#1d2328", "plastic", rough=0.05, wear=0.4)
    frame = pk.mat(f"{name}_window_frame", "#e2ded6" if kind != "city" else "#3a3a3a", "paint", wear=1.2)
    roof_m = pk.mat(f"{name}_roof", "#4a4643", "concrete")
    blds = []
    for s in side_list:
        x = -length / 2
        while x < length / 2:
            bw = rng.uniform(7, 16) if kind != "suburb" else rng.uniform(9, 14)
            bd = rng.uniform(8, 14)
            bh = rng.uniform(hmin, hmax)
            gap = rng.uniform(0, 0.4) if kind != "suburb" else rng.uniform(4, 9)
            setback = road_width / 2 + 0.2 + sidewalk + (0.0 if kind != "suburb" else rng.uniform(4, 7))
            col, fk = rng.choice(facade_kinds)
            fm = pk.mat(f"{name}_facade_{len(blds)}", col, fk, wear=rng.uniform(0.8, 1.6), scale=1.0)
            lx = x + bw / 2
            ly = s * (setback + bd / 2)
            b = pk.box(f"{name}_building_{len(blds)}", (bw, bd, bh), W(lx, ly, bh / 2), (0, 0, heading), mat=fm, bevel=0.03)
            blds.append(b)
            face_y = s * setback
            _window_grid(f"{name}_building_{len(blds) - 1}", -bw / 2 + 0.6, bw / 2 - 0.6, 0.0, bh - 0.5, face_y - ly,
                         -s, heading, W(lx, ly, 0), glass, frame,
                         ground_floor="shop" if kind != "suburb" and rng.random() < 0.6 else "plain", rng=rng)
            if kind == "suburb":       # pitched roof
                pk.extrude(f"{name}_roof_{len(blds) - 1}", [(-bd / 2 - 0.4, 0), (bd / 2 + 0.4, 0), (0, rng.uniform(2.2, 3.2))],
                           bw + 0.6, W(lx, ly, bh), (90, 0, heading + 90), mat=roof_m, bevel=0.02)
            else:                      # parapet
                pk.box(f"{name}_parapet_{len(blds) - 1}", (bw, 0.3, 0.6), W(lx, s * setback + s * 0.15, bh + 0.3),
                       (0, 0, heading), mat=fm, bevel=0.01)
            x += bw + gap
    out["buildings"] = blds
    # street lamps and utility poles with wires
    metal = pk.mat(f"{name}_pole_metal", "#5d6063", "metal", rough=0.5, wear=1.5)
    wood = pk.mat(f"{name}_pole_wood", "#5b4a3a", "wood", wear=1.8)
    if lamps:
        for i, lx in enumerate(np.arange(-length / 2 + 10, length / 2, 28.0)):
            s = 1 if i % 2 else -1
            p = W(lx, s * (road_width / 2 + 0.6))
            pk.cylinder(f"{name}_lamp_pole_{i}", 0.08, 7.5, (p[0], p[1], 3.75), mat=metal, segments=16)
            arm_end = W(lx, s * (road_width / 2 - 1.2), 7.6)
            pk.tube(f"{name}_lamp_arm_{i}", [(p[0], p[1], 7.3), W(lx, s * (road_width / 2), 7.7), arm_end], 0.05, mat=metal)
            pk.box(f"{name}_lamp_head_{i}", (0.6, 0.25, 0.12), (arm_end[0], arm_end[1], 7.55), (0, 0, heading), mat=metal)
    if poles:
        wire_m = pk.mat(f"{name}_wire", "#151515", "rubber")
        tops = []
        for i, lx in enumerate(np.arange(-length / 2 + 4, length / 2, 32.0)):
            p = W(lx, -(road_width / 2 + sidewalk - 0.4))
            pk.cylinder(f"{name}_utility_pole_{i}", 0.13, 10.0, (p[0], p[1], 5.0), mat=wood, segments=12)
            pk.box(f"{name}_crossarm_{i}", (0.12, 1.8, 0.12), (p[0], p[1], 9.4), (0, 0, heading), mat=wood)
            tops.append(p)
        for j in range(len(tops) - 1):
            for k_, off in enumerate((-0.8, 0.0, 0.8)):
                a, b = Vector(tops[j]), Vector(tops[j + 1])
                d = Vector((-sa, ca, 0)) * off
                mid = (a + b) / 2 + d
                pk.tube(f"{name}_wire_{j}_{k_}", [((a + d).x, (a + d).y, 9.45), (mid.x, mid.y, 8.6), ((b + d).x, (b + d).y, 9.45)],
                        0.012, mat=wire_m)
    # parked cars and street trees
    cars_out = []
    for i in range(int(cars)):
        s = rng.choice((-1, 1))
        lx = rng.uniform(-length / 2 + 8, length / 2 - 8)
        cars_out.append(car(f"{name}_car_{i}", W(lx, s * (road_width / 2 - 1.1)), heading + (0 if s < 0 else 180) + rng.uniform(-2, 2),
                            kind=rng.choice(["sedan", "sedan", "hatchback", "suv", "van"]), seed=seed * 100 + i))
    out["cars"] = cars_out
    for i in range(int(trees)):
        s = rng.choice((-1, 1))
        lx = rng.uniform(-length / 2 + 5, length / 2 - 5)
        p = W(lx, s * (road_width / 2 + 0.2 + sidewalk * 0.55))
        pk.tree(f"{name}_tree_{i}", (p[0], p[1], 0.14), height=rng.uniform(6, 11), seed=seed * 50 + i, leaves=3500)
    if snow > 0:
        sn = pk.mat(f"{name}_snow", "#f0f3f6", "snow")
        piles = []
        for s in (-1, 1):
            for lx in np.arange(-length / 2, length / 2, 2.5):
                if rng.random() < 0.8 * snow:
                    piles.append((lx + rng.uniform(-1, 1), s * (road_width / 2 + rng.uniform(-0.5, 0.4)), rng.uniform(0.1, 0.25),
                                  rng.uniform(0.6, 1.4), rng.uniform(0.35, 0.7), rng.uniform(0.12, 0.3)))
        if piles:
            out["snow"] = pk.blob(f"{name}_snow_piles", [W(px, py, pz)[:2] + (pz, rx, ry, rz) for px, py, pz, rx, ry, rz in piles],
                                  mat=sn, resolution=0.08)
    return out


# ----------------------------------------------------------------------------- rooms
def _chair(name, mat_, seat_h=0.45):
    boxes = [((0, 0, seat_h), (0.46, 0.44, 0.05), 0), ((0, 0.2, seat_h + 0.4), (0.46, 0.04, 0.42), 0)]
    for sx in (-0.2, 0.2):
        for sy in (-0.19, 0.19):
            boxes.append(((sx, sy, seat_h / 2), (0.035, 0.035, seat_h), 0))
    return _multi_box(name, boxes, mat_, bevel=0.008)


def room(size=(5.0, 6.0, 2.7), center=(0, 0, 0), kind="living", floor="wood", walls="#d9d3c7", window="left",
         ceiling_light=True, seed=0, name="room"):
    """A closed room (width x, depth y, height z) with floor (wood, tile, carpet, concrete), walls, ceiling,
    skirting, a door, a window with daylight (window on the "left", "right" or "back" wall, or None) and a ceiling
    light; furnished by kind: living, office, hall (rows of chairs, as in a rehearsal room or auditorium), garage
    or empty. Furniture stands along the back (+y) and side walls; put the camera near the front wall (-y) looking
    towards +y. Call sky(...) as well for the daylight in the window. Returns a dict of the parts."""
    rng = random.Random(seed)
    w, d, h = size
    ox, oy, oz = center
    out = {}
    floor_mat = {"wood": lambda: pk.mat(f"{name}_floor", "#8a6646", "wood", scale=0.5, wear=1.3),
                 "tile": lambda: pk.mat(f"{name}_floor", "#bdb7aa", "tile", scale=0.7),
                 "carpet": lambda: pk.mat(f"{name}_floor", "#6e6658", "fabric", wear=1.4),
                 "concrete": lambda: pk.mat(f"{name}_floor", "#8d8a84", "concrete", wear=1.6)}.get(floor, None)
    fm = floor_mat() if floor_mat else pk.mat(f"{name}_floor", "#8a6646", "wood")
    out["floor"] = pk.box(f"{name}_floor", (w, d, 0.05), (ox, oy, oz - 0.025), mat=fm, bevel=0)
    wall_m = pk.mat(f"{name}_wall", walls, "paint", rough=0.85, wear=1.2)
    ceil_m = pk.mat(f"{name}_ceiling", "#e6e3dc", "paint", rough=0.9, wear=0.6)
    out["ceiling"] = pk.box(f"{name}_ceiling", (w, d, 0.08), (ox, oy, oz + h + 0.04), mat=ceil_m, bevel=0)
    t = 0.12
    win = {"left": "x-", "right": "x+", "back": "y+"}.get(window) if window else None
    ww, wh, sill = min(1.8, 0.45 * (d if win in ("x-", "x+") else w)), 1.4, 0.9
    walls_out = []
    for side in ("x-", "x+", "y-", "y+"):
        along_x = side in ("y-", "y+")
        L = w if along_x else d
        pos = {"x-": (ox - w / 2 - t / 2, oy), "x+": (ox + w / 2 + t / 2, oy), "y-": (ox, oy - d / 2 - t / 2),
               "y+": (ox, oy + d / 2 + t / 2)}[side]
        def wb(a0, a1, z0, z1, _s=side, _p=pos, _ax=along_x):
            c = (a0 + a1) / 2
            sz = (a1 - a0, t, z1 - z0) if _ax else (t, a1 - a0, z1 - z0)
            loc = ((_p[0] + c, _p[1], oz + (z0 + z1) / 2) if _ax else (_p[0], _p[1] + c, oz + (z0 + z1) / 2))
            return (loc, sz, 0)
        if side == win:
            a = rng.uniform(-L / 4, L / 4) * 0.5
            pieces = [wb(-L / 2, a - ww / 2, 0, h), wb(a + ww / 2, L / 2, 0, h), wb(a - ww / 2, a + ww / 2, 0, sill),
                      wb(a - ww / 2, a + ww / 2, sill + wh, h)]
            walls_out.append(_multi_box(f"{name}_wall_{side}", pieces, wall_m))
            loc, _, _ = wb(a - ww / 2, a + ww / 2, sill, sill + wh)
            gl = pk.mat(f"{name}_window_glass", "#ffffff", "glass")
            frame_m = pk.mat(f"{name}_window_frame", "#ece9e2", "paint", wear=0.8)
            gsz = (ww, 0.01, wh) if along_x else (0.01, ww, wh)
            pk.box(f"{name}_window_pane", gsz, loc, mat=gl, bevel=0)
            fr = []
            for dz in (-wh / 2, wh / 2):
                fr.append(((loc[0], loc[1], loc[2] + dz), (ww + 0.1, 0.14, 0.06) if along_x else (0.14, ww + 0.1, 0.06), 0))
            for da in (-ww / 2, 0, ww / 2):
                fr.append((((loc[0] + da, loc[1], loc[2]) if along_x else (loc[0], loc[1] + da, loc[2])),
                           (0.06, 0.14, wh) if along_x else (0.14, 0.06, wh), 0))
            _multi_box(f"{name}_window_frame", fr, frame_m)
            inward = {"x-": (1, 0, 0), "x+": (-1, 0, 0), "y+": (0, -1, 0)}[side]
            lp = Vector(loc) + Vector(inward) * 0.1
            pk.area_light(f"{name}_window_light", tuple(lp), tuple(lp + Vector(inward)), size=ww, size_y=wh,
                          power=80.0 * ww * wh, kelvin_k=6500)
        else:
            walls_out.append(_multi_box(f"{name}_wall_{side}", [wb(-L / 2, L / 2, 0, h)], wall_m))
    out["walls"] = walls_out
    skirt = pk.mat(f"{name}_skirting", "#efece6", "paint", wear=1.4)
    _multi_box(f"{name}_skirting", [((ox, oy + s * (d / 2 - 0.01), oz + 0.05), (w, 0.02, 0.1), 0) for s in (-1, 1)] +
               [((ox + s * (w / 2 - 0.01), oy, oz + 0.05), (0.02, d, 0.1), 0) for s in (-1, 1)], skirt)
    door_x = ox + (w / 2 - 0.8) * (-1 if win == "x+" else 1)
    pk.box(f"{name}_door", (0.9, 0.04, 2.05), (door_x if win != "y+" else ox - w / 2 + 0.8, oy + d / 2 - 0.01, oz + 1.025),
           mat=pk.mat(f"{name}_door_wood", "#a3846a", "wood", wear=1.2))
    if ceiling_light:
        pk.cylinder(f"{name}_ceiling_lamp", 0.22, 0.06, (ox, oy, oz + h - 0.03),
                    mat=pk.mat(f"{name}_lamp_shade", "#fff6e0", "emission", emission=3.0))
        pk.area_light(f"{name}_ceiling_light", (ox, oy, oz + h - 0.08), (ox, oy, oz), size=0.4, power=60, kelvin_k=3000)
    wood = pk.mat(f"{name}_furniture_wood", "#6f4f35", "wood", wear=1.2)
    fabric = pk.mat(f"{name}_upholstery", rng.choice(["#5d6670", "#7a6a58", "#4f5a4a", "#8a8178"]), "fabric", wear=1.2)
    if kind == "living":
        sx, sy = ox - w / 4, oy + d / 2 - 0.55
        _multi_box(f"{name}_sofa", [((sx, sy, 0.22), (2.0, 0.9, 0.44), 0), ((sx, sy + 0.35, 0.6), (2.0, 0.2, 0.75), 0),
                                    ((sx - 0.95, sy, 0.45), (0.2, 0.9, 0.5), 0), ((sx + 0.95, sy, 0.45), (0.2, 0.9, 0.5), 0)],
                   fabric, bevel=0.06)
        _multi_box(f"{name}_coffee_table", [((sx, sy - 1.1, 0.42), (1.1, 0.6, 0.04), 0)] +
                   [((sx + a, sy - 1.1 + b, 0.2), (0.04, 0.04, 0.4), 0) for a in (-0.5, 0.5) for b in (-0.25, 0.25)], wood, bevel=0.005)
        pk.plane(f"{name}_rug", (2.4, 1.7), (sx, sy - 1.0, oz + 0.004), mat=pk.mat(f"{name}_rug", "#8a6a5a", "fabric", wear=1.3))
        bx, by = ox + w / 2 - 0.18, oy + d / 4                 # open bookcase against the right wall
        case = [((bx + 0.15, by, 1.0), (0.02, 1.2, 2.0), 0)] + [((bx, by + s_ * 0.59, 1.0), (0.32, 0.02, 2.0), 0) for s_ in (-1, 1)]
        case += [((bx, by, 0.05 + k * 0.48), (0.32, 1.2, 0.025), 0) for k in range(5)]
        _multi_box(f"{name}_bookcase", case, wood, bevel=0.003)
        books = []
        for shelf in range(4):
            yb = by - 0.57
            while yb < by + 0.5:
                bt = rng.uniform(0.025, 0.06)
                bh_ = rng.uniform(0.18, 0.32)
                if rng.random() < 0.08:                          # a gap
                    yb += 0.08
                    continue
                books.append(((bx - 0.01, yb + bt / 2, 0.065 + shelf * 0.48 + bh_ / 2), (0.24, bt, bh_), rng.uniform(-2, 2)))
                yb += bt + 0.004
        _multi_box(f"{name}_books", books, pk.mat(f"{name}_books", "#7a3a2a", "paper", color2="#2a4a6a", wear=1.0))
        pk.box(f"{name}_picture", (0.9, 0.03, 0.6), (ox - w / 4, oy + d / 2 - 0.02, oz + 1.6),
               mat=pk.mat(f"{name}_picture", "#6b7f8a", "paper", color2="#c8b48a"))
    elif kind == "office":
        dx, dy = ox, oy + d / 2 - 0.5
        _multi_box(f"{name}_desk", [((dx, dy, 0.74), (1.6, 0.75, 0.04), 0)] +
                   [((dx + a, dy, 0.36), (0.04, 0.7, 0.72), 0) for a in (-0.76, 0.76)], wood, bevel=0.004)
        pk.box(f"{name}_monitor", (0.6, 0.03, 0.36), (dx, dy + 0.15, 1.0), mat=pk.mat(f"{name}_screen", "#101214", "plastic", rough=0.1))
        _chair(f"{name}_office_chair", fabric).location = (dx, dy - 0.6, oz)
        _multi_box(f"{name}_shelves", [((ox - w / 2 + 0.2, oy + d / 4, 1.0), (0.35, 1.6, 2.0), 0)], wood, bevel=0.01)
    elif kind == "hall":
        chair_m = pk.mat(f"{name}_chairs", rng.choice(["#7a2a2a", "#3a3a40", "#5a4a3a"]), "fabric", wear=1.1)
        proto = _chair(f"{name}_chair", chair_m)
        proto.location = (0, 0, -50)
        i = 0
        for row, yy in enumerate(np.arange(oy - d / 2 + 2.2, oy + d / 2 - 0.6, 0.95)):
            for xx in np.arange(ox - w / 2 + 0.6, ox + w / 2 - 0.5, 0.55):
                c = pk.copy(proto, (xx + rng.uniform(-0.03, 0.03), yy + rng.uniform(-0.04, 0.04), oz),
                            (0, 0, rng.uniform(-4, 4)), name=f"{name}_chair_{i}")
                i += 1
        pk.box(f"{name}_acoustic_panel", (w * 0.7, 0.05, 1.0), (ox, oy + d / 2 - 0.04, oz + 1.9),
               mat=pk.mat(f"{name}_panel", "#7a6a5a", "fabric", wear=0.8))
    elif kind == "garage":
        metal = pk.mat(f"{name}_shelf_metal", "#7d8085", "metal", rough=0.6, wear=1.6)
        _multi_box(f"{name}_shelving", [((ox + w / 2 - 0.3, oy + y_, 1.0), (0.45, 1.8, 0.03), 0) for y_ in (0,)] +
                   [((ox + w / 2 - 0.3, oy, z_), (0.45, 1.8, 0.03), 0) for z_ in (0.3, 0.9, 1.5, 2.0)], metal)
        boxes = [((ox + w / 2 - 0.3 + rng.uniform(-0.05, 0.05), oy + rng.uniform(-0.7, 0.7), z_ + 0.17), (0.35, 0.4, 0.3), 0)
                 for z_ in (0.3, 0.9, 1.5) for _ in range(2)]
        _multi_box(f"{name}_cardboard_boxes", boxes, pk.mat(f"{name}_cardboard", "#a8875a", "paper", wear=1.5))
        pk.box(f"{name}_workbench", (2.0, 0.7, 0.9), (ox, oy + d / 2 - 0.4, 0.45), mat=wood)
    return out


# ----------------------------------------------------------------------------- landscapes
def _value_noise(n, cells, rng):
    g = rng.random((cells + 2, cells + 2))
    t = np.linspace(0, cells, n, endpoint=False)
    i = t.astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    a = g[i[:, None], i[None, :]] * (1 - f[None, :]) + g[i[:, None], i[None, :] + 1] * f[None, :]
    b = g[i[:, None] + 1, i[None, :]] * (1 - f[None, :]) + g[i[:, None] + 1, i[None, :] + 1] * f[None, :]
    return a * (1 - f[:, None]) + b * f[:, None]


def terrain(center=(0, 0), size=None, height=1200.0, kind="mountains", peaks=(), snow_line=None, res=320, seed=0,
            name="terrain", color=None):
    """Natural relief around center: kind mountains (ridged peaks and rock faces), hills (rolling grass) or dunes;
    height = relief in metres (mountains 800-2500, hills 40-200, dunes 10-40); peaks = [(x, y, height, radius), ...] adds summits where the composition needs them.
    snow_line = altitude (m) above which ground that is not too steep is snow-covered (mountains default: 55% of
    height; give a low value for a snowy landscape). Steep slopes show bare rock. The ground within 20 m of
    center is flat at z = 0; a far plain continues to the horizon; use height_at(x, y) to stand things (or the
    camera) on the relief elsewhere. Returns the terrain object."""
    rng = np.random.default_rng(seed)
    size = float(size or {"mountains": 8000.0, "hills": 2500.0, "dunes": 1500.0}.get(kind, 4000.0))
    n = int(res)
    hfield = np.zeros((n, n))
    amp, total = 1.0, 0.0
    for cells in (2, 4, 8, 16, 32, 64, 128):
        v = _value_noise(n, cells, rng)
        if kind == "mountains":
            v = (1 - np.abs(2 * v - 1)) ** 2          # ridges
        hfield += amp * v
        total += amp
        amp *= 0.5 if kind != "dunes" else 0.35
    hfield = (hfield / total - hfield.min() / total)
    hfield = hfield / max(hfield.max(), 1e-6)
    if kind == "mountains":
        hfield = hfield ** 1.6                       # sharp peaks, broad valleys
    xs = np.linspace(-size / 2, size / 2, n) + center[0]
    ys = np.linspace(-size / 2, size / 2, n) + center[1]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    hscale = 1.0
    Z = hfield * height * hscale
    for px, py, ph, pr in peaks:
        Z += ph * np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2 * (pr / 2) ** 2))
    Z = Z - np.percentile(Z, 20)                        # the subject stands low: most of the land rises around it
    r = np.hypot(X - center[0], Y - center[1])
    r0, r1 = 20.0, min(0.08 * size, 400.0)
    w = np.clip((r - r0) / (r1 - r0), 0, 1)
    Z = Z * (w * w * (3 - 2 * w))                       # flat ground (z = 0) within 20 m of center, relief beyond
    edge = np.minimum.reduce([X - X.min(), X.max() - X, Y - Y.min(), Y.max() - Y]) / (0.08 * size)
    zmin = float(Z.min())                             # the far plain lies below everything (never above the camera)
    Z = zmin + (Z - zmin) * np.clip(edge, 0, 1)       # relief fades out at the borders into the far plain
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ii = np.arange(n - 1)
    a = (ii[:, None] * n + ii[None, :]).ravel()
    faces = np.stack([a, a + n, a + n + 1, a + 1], -1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.validate()
    me.shade_smooth()
    o = pk._link(bpy.data.objects.new(name, me))
    if snow_line is None:
        snow_line = 0.55 * height * hscale if kind == "mountains" else 1e9
    m = _terrain_material(f"{name}_ground", kind, float(snow_line), color)
    o.data.materials.append(m)
    far = pk.plane(f"{name}_far_plain", (60000, 60000), (center[0], center[1], zmin - 0.5), mat=m)
    return o


def _terrain_material(name, kind, snow_line, color):
    m = pk.mat(name, color or {"mountains": "#5e5a52", "hills": "#56693a", "dunes": "#c8a876"}.get(kind, "#6a6a5a"),
               "rock" if kind == "mountains" else ("sand" if kind == "dunes" else "grass"), scale=20.0)
    nt = m.node_tree
    T = pk._NT(nt)
    b = nt.nodes["Principled BSDF"]
    geo = T.node("ShaderNodeNewGeometry")
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(geo.outputs["Normal"], sep.inputs[0])
    pos = T.node("ShaderNodeSeparateXYZ")
    T.link(geo.outputs["Position"], pos.inputs[0])
    wob = T.maprange(T.noise(geo.outputs["Position"], 0.004, 6, 0.6), 0, 1, -0.25 * max(snow_line, 1) * 0.2, 0.25 * max(snow_line, 1) * 0.2)
    zz = T.math("ADD", pos.outputs["Z"], wob)
    flat = T.maprange(sep.outputs["Z"], 0.55, 0.8, 0, 1)
    base = b.inputs["Base Color"].links[0].from_socket
    col = base
    if kind in ("mountains", "hills"):
        grass_or_rock = T.mix(T.maprange(sep.outputs["Z"], 0.7, 0.9, 0, 1), base, pk.rgb("#4f5f33" if kind == "mountains" else "#5a7038"))
        col = T.mix(T.maprange(pos.outputs["Z"], 0, 0.5 * snow_line if snow_line < 1e8 else 1e9, 0, 1), grass_or_rock, base) \
            if kind == "mountains" else grass_or_rock
    if snow_line < 1e8:
        snow = T.math("MULTIPLY", T.maprange(zz, snow_line - 30, snow_line + 30, 0, 1), flat)
        col = T.mix(snow, col, pk.rgb("#eef2f6"))
    T.link(col, b.inputs["Base Color"])
    return m


def forest(area=(-30, 30, 10, 60), n=40, kind="mixed", undergrowth=True, seed=0, name="forest", heights=(8, 18)):
    """A wood: n trees (kind broadleaf, conifer, mixed or bare winter trees) over area=(x0, x1, y0, y1), with bushes,
    fallen branches and leaf litter on the ground when undergrowth=True. Keep the subject's spot clear: trees closer
    than 1.5 m to (0, 0) are skipped."""
    rng = random.Random(seed)
    x0, x1, y0, y1 = area
    placed = []
    for i in range(int(n) * 4):
        if len(placed) >= n:
            break
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if math.hypot(x, y) < 1.5 or any((x - px) ** 2 + (y - py) ** 2 < 2.5 ** 2 for px, py in placed):
            continue
        placed.append((x, y))
        k = kind if kind in ("broadleaf", "conifer") else ("conifer" if rng.random() < 0.4 else "broadleaf")
        bare = kind == "bare"
        pk.tree(f"{name}_tree_{len(placed)}", (x, y, 0), height=rng.uniform(*heights), kind="broadleaf" if bare else k,
                seed=seed * 1000 + i, leaves=0 if bare else 4000)
    if undergrowth:
        for j in range(int(n * 0.6)):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if math.hypot(x, y) < 2:
                continue
            pk.tree(f"{name}_bush_{j}", (x, y, 0), height=rng.uniform(0.6, 1.6), kind="bush", seed=seed * 2000 + j, leaves=1500)
        twig = pk.mat(f"{name}_deadwood", "#4a3c2e", "bark", scale=0.3)
        for j in range(int(n * 0.3)):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            a = rng.uniform(0, math.pi)
            L = rng.uniform(1, 3)
            pk.tube(f"{name}_fallen_branch_{j}", [(x, y, 0.05), (x + L / 2 * math.cos(a), y + L / 2 * math.sin(a), 0.08),
                                                (x + L * math.cos(a), y + L * math.sin(a), 0.04)], rng.uniform(0.03, 0.08), mat=twig)
        leaf = pk.sphere(f"{name}_litter_leaf", 0.035, (0, 0, -60), scale=(1, 0.6, 0.06),
                         mat=pk.mat(f"{name}_litter", "#7a5a2e", "foliage", color2="#4a3a22"))
        pk.scatter(leaf, int(n * 8), (x0, x1, y0, y1), seed=seed + 7, z=0.004)
    return placed


def studio(color="#d8d4cc", size=(4.0, 3.0, 2.5), light="soft", center=(0, 0, 0), name="studio"):
    """Product / portrait studio: a seamless paper backdrop (floor curving up into the back wall at +y) with
    softbox lights (light soft, dramatic or rim) and a dim world. The subject stands near center."""
    w, d, h = size
    ox, oy, oz = center
    prof = []
    r = 0.8
    for i in range(13):
        a = (math.pi / 2) * i / 12
        prof.append((oy + d / 2 - r + r * math.sin(a), oz + r - r * math.cos(a)))
    prof = [(oy - d, oz)] + prof + [(oy + d / 2, oz + h)]
    verts, faces = [], []
    for j, xx in enumerate((ox - w, ox + w)):
        for (yy, zz) in prof:
            verts.append((xx, yy, zz))
    m = len(prof)
    for i in range(m - 1):
        faces.append((i, i + 1, m + i + 1, m + i))
    back = pk.mesh_object(f"{name}_backdrop", verts, faces, mat=pk.mat(f"{name}_paper", color, "paper", wear=0.6))
    pk.world("#808080", 0.05)
    key = {"soft": 400, "dramatic": 500, "rim": 300}.get(light, 400)
    pk.area_light(f"{name}_key_light", (ox - 1.6, oy - 1.6, oz + 1.9), (ox, oy, oz + 0.4), size=1.2, size_y=1.6, power=key,
                  kelvin_k=5200)
    if light in ("soft", "rim"):
        pk.area_light(f"{name}_fill_light", (ox + 2.0, oy - 1.2, oz + 1.2), (ox, oy, oz + 0.4), size=2.0, power=key * 0.35,
                      kelvin_k=5200)
    if light in ("rim", "dramatic"):
        pk.area_light(f"{name}_rim_light", (ox + 1.0, oy + 1.4, oz + 1.8), (ox, oy, oz + 0.5), size=0.5, power=key * 0.6,
                      kelvin_k=5600)
    return back


# ----------------------------------------------------------------------------- animals
def dog(name="dog", loc=(0, 0, 0), heading=-90.0, height=0.5, coat="#f1ede6", coat2="#5b3a24", pattern="patches",
        ears="long", fur=0.02, pose="standing", head_turn=0.0, head_tilt=0.0, eye_color="#4a2c14", seed=0,
        head=1.0, muzzle=1.0, build=1.0):
    """A dog standing (or sitting) at loc, facing `heading` (-90 = towards a camera on -y); height = shoulder height
    in metres. One smooth body with real fur strands: coat = main colour, coat2 = second colour; pattern patches
    (spaniel-like: coat2 head and ears, white blaze and muzzle, coat2 patches on a coat body), saddle (coat2 back),
    solid or speckled; ears long (spaniel), floppy (retriever) or pointy (shepherd); fur = body fur length (m);
    head_turn / head_tilt in degrees. Returns the body object (plus name_eye_l/r and name_nose)."""
    H = float(height)
    L = 1.1 * H
    real = CREATURE_STYLE == "real"
    sit = pose == "sitting"
    lie = pose == "lying" and real
    hx, hz = 0.5 * L, (0.62 if lie else 1.0) * H
    hs, ms, bs = float(head), float(muzzle), float(build)
    ear_len = {"long": 0.36, "floppy": 0.24, "pointy": 0.15}.get(ears, 0.3) * H
    R = {}   # region -> list of ellipsoids (dog-local x forward, y left, z up): (x, y, z, rx, ry, rz)
    R["body"] = [(0.27 * L, 0, 0.62 * H, 0.18 * H, 0.15 * H, 0.2 * H), (0.0, 0, 0.64 * H, 0.32 * L, 0.14 * H, 0.16 * H),
                 (-0.3 * L, 0, (0.5 if sit else 0.64) * H, 0.15 * H, 0.13 * H, 0.15 * H),
                 (0.4 * L, 0, 0.85 * H, 0.09 * H, 0.08 * H, 0.12 * H), (-0.5 * L, 0, 0.74 * H, 0.09 * H, 0.025 * H, 0.03 * H)]
    if real:
        R["body"] = [(b[0], b[1], (b[2] - (0.36 * H if lie else 0)), b[3], b[4] * bs, b[5] * bs) for b in R["body"]]
        if lie:
            R["body"][-1] = (-0.55 * L, 0.05 * H, 0.08 * H, 0.12 * H, 0.025 * H, 0.03 * H)   # tail on the floor
    R["head"] = [(hx, 0, hz, 0.14 * H * hs, 0.115 * H * hs, 0.125 * H * hs)]
    mw = 0.048 if real else 0.065          # real dogs: the muzzle is clearly narrower than the skull
    R["muzzle"] = [(hx + (0.16 + 0.04 * (ms - 1)) * H * hs, 0, hz - 0.055 * H * hs, 0.11 * H * hs * ms, mw * H * hs,
                    (0.052 if real else 0.06) * H * hs)]
    if pattern == "patches":
        R["muzzle"] += [(hx + 0.07 * H + 0.025 * H * k, 0, hz + 0.1 * H - 0.04 * H * k, 0.022 * H, 0.022 * H, 0.03 * H)
                        for k in range(3)]
    R["ears"] = []
    for s_ in (-1, 1):
        if ears == "pointy":
            R["ears"].append((hx - 0.03 * H, s_ * 0.07 * H, hz + 0.14 * H, 0.035 * H, 0.015 * H, ear_len / 2))
        else:
            R["ears"].append((hx - 0.02 * H, s_ * 0.12 * H, hz - ear_len / 2 + 0.05 * H, 0.05 * H, 0.018 * H, ear_len / 2))
    R["legs"] = []
    if lie:   # front legs stretched forward on the floor, hind legs folded beside the hips
        for s_ in (-1, 1):
            y = s_ * 0.08 * H
            R["legs"] += [(0.42 * L, y, 0.07 * H, 0.16 * H, 0.04 * H * bs, 0.04 * H * bs),
                          (0.62 * L, y, 0.035 * H, 0.06 * H, 0.04 * H, 0.03 * H),
                          (-0.24 * L, s_ * 0.13 * H, 0.14 * H, 0.15 * H, 0.06 * H * bs, 0.1 * H),
                          (-0.1 * L, s_ * 0.15 * H, 0.03 * H, 0.08 * H, 0.035 * H, 0.028 * H)]
    for fx, back in (() if lie else ((0.27 * L, False), (-0.3 * L, True))):
        for s_ in (-1, 1):
            y = s_ * (0.09 if back else 0.08) * H
            if sit and back:
                R["legs"] += [(fx + 0.05 * L, y * 1.2, 0.22 * H, 0.14 * H, 0.07 * H, 0.11 * H),
                              (fx + 0.16 * L, y, 0.03 * H, 0.07 * H, 0.035 * H, 0.028 * H)]
                continue
            lb = bs if real else 1.0
            R["legs"] += [(fx, y, 0.42 * H, (0.08 if back else 0.05) * H * lb, 0.045 * H * lb, 0.12 * H),
                          (fx + (-0.03 if back else 0.01) * L, y, 0.2 * H, 0.03 * H * lb, 0.03 * H * lb, 0.13 * H),
                          (fx + 0.03 * L, y, 0.03 * H, 0.05 * H, 0.035 * H, 0.028 * H)]
    turn, tilt = math.radians(head_turn), math.radians(head_tilt)
    pivot = Vector((0.4 * L, 0, (0.5 if lie else 0.85) * H))
    rot = Matrix.Rotation(math.radians(heading), 3, "Z")
    base = Vector(loc)

    def place(b, head=False):
        p = Vector(b[:3])
        if head:
            p = Matrix.Rotation(turn, 3, "Z") @ Matrix.Rotation(tilt, 3, "X") @ (p - pivot) + pivot
        p = rot @ p + base
        return (p.x, p.y, p.z, *b[3:])

    owner, balls = [], []
    for region, bl in R.items():
        for b in bl:
            balls.append(place(b, head=region in ("head", "muzzle", "ears")))
            owner.append(region)
    mb = pk.blob(name, balls, mat=pk.mat(f"{name}_skin", coat, "fur"), resolution=0.008 * H / 0.5)
    obj = pk._as_mesh(mb)
    # region of every vertex = the ellipsoid it is most inside (orientation ignored: small rotations only)
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    C = np.array([b[:3] for b in balls])
    A = np.array([b[3:6] for b in balls])
    dist = np.linalg.norm((co[:, None, :] - C[None]) / A[None], axis=2)
    own = np.array(owner)[dist.argmin(1)]
    spaniel = pattern == "patches"
    dark = coat2 if pattern != "solid" else coat
    look = {  # region: colour, fur length factor, curl, colour patches
        "body": (coat, 1.0, 0.15, spaniel), "legs": (coat, 0.6, 0.1, False),
        "head": (dark if spaniel else coat, 0.35, 0.05, False), "muzzle": (coat, 0.45 if real else 0.25, 0.0, False),
        "ears": (dark if pattern in ("patches", "saddle") else coat, 1.4 if ears == "long" else 0.8,
                 0.3 if ears == "long" else 0.1, False)}
    me = obj.data
    dark_skin = pk.mat(f"{name}_skin_dark", dark, "fur")
    me.materials.append(dark_skin)
    dark_slot = len(me.materials) - 1
    poly_v = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", poly_v)
    loop_v = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_v)
    face_region = own[loop_v[poly_v]]
    for i, region in enumerate(R):
        idx = np.nonzero(own == region)[0].tolist()
        if not idx:
            continue
        vg = obj.vertex_groups.new(name=region)
        vg.add(idx, 1.0, "REPLACE")
        col, lf, curl, patches = look[region]
        if col == dark and dark != coat:              # the skin under dark fur is dark too
            mi = np.zeros(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", mi)
            mi[face_region == region] = dark_slot
            me.polygons.foreach_set("material_index", mi)
        # the density group drops strands outside the region: ask for the whole surface's worth
        frac = max(len(idx) / len(own), 1e-3)
        dens = 1100 * sum(b[3] * b[4] for b in R[region]) / (0.1 * H) ** 2
        if real:
            feather = {"ears": 1.3 if ears == "long" else 1.0, "legs": 0.9, "body": 1.1}.get(region, 1.0)
            ps = pk.hair(obj, length=fur * lf * feather, count=int(min(45000, dens / frac)), color=col,
                         color2=coat2 if pattern == "speckled" else col, root=0.0003 * H / 0.5, children=8, spread=0.15,
                         curl=curl * 1.3 + 0.05, gravity=0.0, kind="fur", seed=seed + i, density_group=region,
                         clump=0.45)
            _groom(ps, rot, region, fur * lf * feather)
        else:
            ps = pk.hair(obj, length=fur * lf, count=int(min(60000, dens / frac)), color=col,
                         color2=coat2 if pattern == "speckled" else col, root=0.00045 * H / 0.5, children=5, spread=0.12,
                         curl=curl, gravity=0.8, kind="fur", seed=seed + i, density_group=region)
        if patches:
            _patch_fur(ps, obj, col, coat2, seed)
        if pattern == "saddle" and region == "body":
            _saddle_fur(obj, coat2)
        if real:
            _hair_shader(ps)
    if real:
        _real_face(name, place, hx, hz, H * hs, ms, heading)
        obj["creature"] = name
        return obj
    eye_m = pk.mat(f"{name}_eye", eye_color, "ceramic", rough=0.04, wear=0)
    for s_ in (-1, 1):
        p = place((hx + 0.115 * H, s_ * 0.075 * H, hz + 0.035 * H), head=True)
        pk.sphere(f"{name}_eye_{'l' if s_ > 0 else 'r'}", 0.024 * H, p[:3], mat=eye_m, segments=24)
    p = place((hx + 0.27 * H, 0, hz - 0.04 * H), head=True)
    pk.sphere(f"{name}_nose", 0.032 * H, p[:3], scale=(1, 1.3, 0.85), mat=pk.mat(f"{name}_nose", "#3a2522", "leather", rough=0.3),
              segments=24)
    return obj


def _groom(ps, rot, region, length):
    """Comb the fur: lying back towards the tail and down (ears hang straight down), clumped, with kinks."""
    st = ps.settings
    v = length / 4.0
    d = Vector((0, 0, -1.0)) if region == "ears" else (rot @ Vector((-0.8, 0, -0.6))).normalized()
    if region == "legs":
        d = Vector((0, 0, -1.0))
    st.object_align_factor = tuple(0.6 * v * d)   # combing; the length stays (hair_length = 4 x normal_factor)
    st.hair_length = float(length)
    st.clump_shape = 0.3
    st.roughness_2 = 0.35 * length
    st.roughness_2_size = 1.0
    st.roughness_2_threshold = 0.6
    st.child_length = 1.0
    st.child_length_threshold = 0.45      # a share of the strands is shorter: uneven coat


def _hair_shader(ps):
    """Physically based hair (Principled Hair BSDF, direct colouring) on top of the strand colour network."""
    m = bpy.data.materials[ps.settings.material_slot]
    if m.get("real_hair"):
        return
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    col = b.inputs["Base Color"].links[0].from_socket
    hb = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    try:
        hb.parametrization = "COLOR"
    except Exception:  # noqa: BLE001
        pass
    nt.links.new(col, hb.inputs["Color"])
    for k, v in (("Roughness", 0.38), ("Radial Roughness", 0.45), ("Coat", 0.15), ("Random Roughness", 0.3)):
        if k in hb.inputs:
            hb.inputs[k].default_value = v
    out = nt.nodes["Material Output"]
    nt.links.new(hb.outputs[0], out.inputs["Surface"])
    m["real_hair"] = 1


def _real_face(name, place, hx, hz, Hh, ms, heading):
    """Eyes with a wet cornea and dark lid rims set into the skull, a wet leather nose with nostrils."""
    eye = bpy.data.materials.new(f"{name}_eye")
    eye.use_nodes = True
    b = eye.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = pk.rgb("#1c120b", lo=0)
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.02
    eye["clean"] = True
    lid = pk.mat(f"{name}_lid", "#2a1c17", "leather", rough=0.55, wear=0.3)
    for s_ in (-1, 1):
        side = "l" if s_ > 0 else "r"
        p = place((hx + 0.108 * Hh, s_ * 0.074 * Hh, hz + 0.035 * Hh), head=True)
        pk.sphere(f"{name}_eye_{side}", 0.019 * Hh, p[:3], mat=eye, segments=24)
        q = place((hx + 0.1 * Hh, s_ * 0.075 * Hh, hz + 0.047 * Hh), head=True)
        pk.sphere(f"{name}_lid_{side}", 0.023 * Hh, q[:3], rot=(0, 0, heading), scale=(0.75, 1.0, 0.5), mat=lid, segments=20)
    nose = pk.mat(f"{name}_nose", "#241816", "leather", rough=0.35, wear=0.4)
    nb = nose.node_tree.nodes.get("Principled BSDF")
    if nb is not None:
        nb.inputs["Coat Weight"].default_value = 0.6
        nb.inputs["Coat Roughness"].default_value = 0.15
    tip = hx + (0.27 + 0.04 * (ms - 1) + 0.11 * (ms - 1)) * Hh
    p = place((tip, 0, hz - 0.045 * Hh), head=True)
    pk.sphere(f"{name}_nose", 0.03 * Hh, p[:3], rot=(0, 0, heading), scale=(0.85, 1.25, 0.8), mat=nose, segments=24)
    dark = pk.mat(f"{name}_nostril", "#0b0706", "rubber", rough=0.6, wear=0)
    for s_ in (-1, 1):
        q = place((tip + 0.022 * Hh, s_ * 0.013 * Hh, hz - 0.048 * Hh), head=True)
        pk.sphere(f"{name}_nostril_{'l' if s_ > 0 else 'r'}", 0.007 * Hh, q[:3], rot=(0, 0, heading), scale=(0.6, 1, 0.7),
                  mat=dark, segments=12)


def _saddle_fur(obj, c2):
    m = [mm for mm in obj.data.materials if mm and mm.name.endswith("_fur")][0]
    T = pk._NT(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(T.node("ShaderNodeTexCoord").outputs["Object"], sep.inputs[0])
    zmax = max(v.co.z for v in obj.data.vertices)
    f = T.maprange(sep.outputs["Z"], zmax - 0.12 * (zmax - min(v.co.z for v in obj.data.vertices)), zmax, 0, 1)
    old = b.inputs["Base Color"].links[0].from_socket
    T.link(T.mix(f, old, pk.rgb(c2)), b.inputs["Base Color"])


def _patch_fur(ps, obj, c1, c2, seed):
    """Large colour patches on the fur (object-space noise) instead of per-strand variation."""
    m = bpy.data.materials[ps.settings.material_slot]
    nt = m.node_tree
    T = pk._NT(nt)
    b = nt.nodes["Principled BSDF"]
    tc = T.node("ShaderNodeTexCoord").outputs["Object"]
    n = T.noise(tc, 4.0, 3, 0.5)
    f = T.maprange(n, 0.5, 0.56, 0, 1)
    old = b.inputs["Base Color"].links[0].from_socket
    T.link(T.mix(f, old, pk.rgb(c2)), b.inputs["Base Color"])


# ----------------------------------------------------------------------------- people
def _chain(p0, p1, r0, r1, n=None):
    """Balls along a segment (a smooth tapered capsule) as metaball elements (x, y, z, r)."""
    p0, p1 = Vector(p0), Vector(p1)
    n = max(3, int((p1 - p0).length / (0.3 * min(r0, r1))) + 1)    # close spacing: no beads
    out = []
    for i in range(n):
        t = i / max(1, n - 1)
        p = p0.lerp(p1, t)
        out.append((p.x, p.y, p.z, r0 + (r1 - r0) * t))
    return out


def _wrinkles(obj, strength=0.006, scale=0.08):
    """Cloth folds: a gentle displacement by procedural noise (Blender's built-in Clouds texture)."""
    tex = bpy.data.textures.new(f"{obj.name}_folds", type="CLOUDS")
    tex.noise_scale = scale
    tex.noise_depth = 2
    m = obj.modifiers.new("folds", "DISPLACE")
    m.texture = tex
    m.strength = strength
    m.mid_level = 0.5
    m.texture_coords = "OBJECT"
    return m


def person(name="person", loc=(0, 0, 0), heading=-90.0, height=1.75, sex="male", build=0.5, pose="standing",
           arms="down", skin="#c8967a", hair="short", hair_color="#3a2a1e", top="tshirt", top_color="#3b4f68",
           bottom="jeans", bottom_color="#2c3a52", shoes_color="#2b2b2b", eye_color="#4a3020", head_turn=0.0,
           head_tilt=0.0, seed=0):
    """A clothed person at loc (feet on the ground, or the seat for pose="sitting" at loc z = 0 with a seat
    0.46 m high), facing `heading` (-90 = towards a camera on -y). sex male / female; build 0 (slim) - 1 (heavy);
    pose standing, sitting, kneeling or walking; arms down, forward (holding something in front of the chest),
    hips or up; hair short, long or bald; top tshirt, shirt, jacket or sweater; bottom jeans, trousers, shorts
    or skirt. Returns a dict with world positions "hands" (left, right), "head", "eyes", "chest" and the parts."""
    s = float(height) / 1.75
    fem = sex == "female"
    bw = 0.88 + 0.32 * float(build)                   # width factor
    sh_w = (0.17 if fem else 0.195) * bw               # half shoulder width
    hip_w = (0.095 if fem else 0.085) * bw
    # joints in body space for a 1.75 m person (x forward, y left, z up), before pose
    pelvis_z = 0.93
    J = {}
    if pose == "sitting":
        pelvis_z = 0.46 + 0.1
    if pose == "kneeling":
        pelvis_z = 0.62
    J["pelvis"] = Vector((0, 0, pelvis_z))
    J["chest"] = J["pelvis"] + Vector((0, 0, 0.36))
    J["neck"] = J["pelvis"] + Vector((-0.01, 0, 0.55))
    J["head"] = J["pelvis"] + Vector((0.01, 0, 0.68))
    for side, sg in (("l", 1), ("r", -1)):
        sh = J["pelvis"] + Vector((-0.01, sg * sh_w, 0.48))
        J[f"shoulder_{side}"] = sh
        if arms == "forward":
            el = sh + Vector((0.12, sg * 0.03, -0.24))
            wr = el + Vector((0.27, -sg * 0.05, 0.06))
        elif arms == "hips":
            el = sh + Vector((-0.06, sg * 0.14, -0.24))
            wr = J["pelvis"] + Vector((0.02, sg * (hip_w + 0.09), 0.12))
        elif arms == "up":
            el = sh + Vector((0.02, sg * 0.06, 0.28))
            wr = el + Vector((0.02, -sg * 0.02, 0.27))
        else:
            swing = (0.08 if sg > 0 else -0.08) if pose == "walking" else 0.0
            el = sh + Vector((swing, sg * 0.03, -0.29))
            wr = el + Vector((swing * 1.4 + 0.03, sg * 0.0, -0.26))
        J[f"elbow_{side}"], J[f"wrist_{side}"] = el, wr
        J[f"hand_{side}"] = wr + (wr - el).normalized() * 0.08
        hp = J["pelvis"] + Vector((0, sg * hip_w, -0.06))
        J[f"hip_{side}"] = hp
        if pose == "sitting":
            kn = hp + Vector((0.44, sg * 0.03, 0.02))
            an = kn + Vector((0.02, 0, -0.46))
        elif pose == "kneeling":
            if sg > 0:                       # left knee down, right foot planted (one-knee kneel)
                kn = Vector((hp.x - 0.05, hp.y, 0.06))
                an = kn + Vector((-0.38, 0, 0.02))
            else:
                kn = hp + Vector((0.42, sg * 0.02, 0.05))
                an = Vector((kn.x + 0.02, kn.y, 0.09))
        elif pose == "walking":
            st = 0.17 * sg
            kn = hp + Vector((st, 0, -0.43))
            an = kn + Vector((st * 0.6 - 0.02, 0, -0.42))
        else:
            kn = hp + Vector((0.01, sg * 0.01, -0.44))
            an = kn + Vector((-0.01, 0, -0.43))
        J[f"knee_{side}"], J[f"ankle_{side}"] = kn, an
        J[f"toe_{side}"] = an + Vector((0.14, 0, -0.04)) if pose != "kneeling" or sg < 0 else an + Vector((-0.12, 0, -0.03))
    # head pose
    hrot = Matrix.Rotation(math.radians(head_turn), 3, "Z") @ Matrix.Rotation(math.radians(head_tilt), 3, "X")
    hc = J["head"]

    def H_(p):
        return hrot @ (Vector(p) - hc) + hc

    R = Matrix.Rotation(math.radians(heading), 3, "Z")
    base = Vector(loc)

    def W(p):
        v = R @ (Vector(p) * s) + base
        return v

    def balls_w(balls):
        out = []
        for b in balls:
            p = W(b[:3])
            out.append((p.x, p.y, p.z, *(r * s for r in b[3:])))
        return out

    short_sleeves = top == "tshirt"
    bare_legs = bottom in ("shorts", "skirt")
    # ---------------- skin: head, neck, hands (+ bare forearms / shins)
    head = [(*H_(hc + Vector((0, 0, 0))), 0.102 if not fem else 0.097, 0.082 if not fem else 0.078, 0.118),
            (*H_(hc + Vector((0.035, 0, -0.07))), 0.055, 0.052 if not fem else 0.046, 0.045),          # jaw / chin
            (*H_(hc + Vector((0.093, 0, 0.0))), 0.014, 0.011, 0.022),                                  # nose
            (*H_(hc + Vector((0.085, 0, -0.022))), 0.018, 0.013, 0.01)]                                # nose tip
    for sg in (1, -1):
        head.append((*H_(hc + Vector((-0.01, sg * 0.077, 0.0))), 0.012, 0.008, 0.028))                 # ears
        head.append((*H_(hc + Vector((0.06, sg * 0.042, -0.035))), 0.028, 0.03, 0.03))                 # cheeks
    neck = [(J["neck"].x, 0, J["neck"].z, 0.055 if not fem else 0.048, 0.058 if not fem else 0.05, 0.07)]
    skin_b = [(*b[:3], *b[3:]) for b in head + neck]
    hand_balls = []
    for side in ("l", "r"):
        hb = _chain(J[f"wrist_{side}"], J[f"hand_{side}"], 0.032, 0.03, 3)
        hand_balls += [(x, y, z, r * 1.0, r * 0.6, r * 1.3) for x, y, z, r in hb]
        if short_sleeves:
            hand_balls += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"elbow_{side}"], J[f"wrist_{side}"], 0.038 * bw, 0.03, 5)]
            hand_balls += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"shoulder_{side}"] + (J[f"elbow_{side}"] - J[f"shoulder_{side}"]) * 0.5,
                                                                        J[f"elbow_{side}"], 0.043 * bw, 0.039 * bw, 3)]
        if bare_legs:
            hand_balls += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"knee_{side}"], J[f"ankle_{side}"], 0.05 * bw, 0.035, 6)]
    skin_m = pk.mat(f"{name}_skin", skin, "skin")
    skin_obj = pk.blob(f"{name}_skin", balls_w(skin_b + hand_balls), mat=skin_m, resolution=0.006 * s)
    # ---------------- top (torso, sleeves)
    tb = [(0.0, 0, J["chest"].z - 0.02, 0.115 * bw * (1.05 if fem else 1), sh_w * 0.92, 0.15),
          (0.01, 0, J["pelvis"].z + 0.17, 0.105 * bw, sh_w * 0.8 * (1.08 if fem else 1), 0.13),
          (0.0, 0, J["pelvis"].z + 0.04, 0.11 * bw, hip_w + 0.07 * bw, 0.07)]
    if fem:
        tb += [(0.07, sg * 0.07, J["chest"].z + 0.02, 0.06, 0.06, 0.055) for sg in (1, -1)]
    for side in ("l", "r"):
        shp = J[f"shoulder_{side}"]
        tb.append((shp.x, shp.y * 0.9, shp.z - 0.035, 0.055 * bw, 0.05 * bw, 0.05))
        sleeve_end = (J[f"shoulder_{side}"] + (J[f"elbow_{side}"] - J[f"shoulder_{side}"]) * 0.55) if short_sleeves else J[f"wrist_{side}"]
        tb += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"shoulder_{side}"], J[f"elbow_{side}"], 0.052 * bw, 0.045 * bw, 5)
               if not short_sleeves or (Vector((x, y, z)) - J[f"shoulder_{side}"]).length <= (sleeve_end - J[f"shoulder_{side}"]).length + 1e-6]
        if not short_sleeves:
            tb += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"elbow_{side}"], J[f"wrist_{side}"], 0.045 * bw, 0.037, 5)]
    kind_top = "leather" if top == "jacket" else "fabric"
    top_obj = pk.blob(f"{name}_top", balls_w(tb), mat=pk.mat(f"{name}_top", top_color, kind_top, wear=1.2), resolution=0.008 * s)
    # ---------------- bottom (hips, legs)
    bb = [(0.0, 0, J["pelvis"].z - 0.02, 0.11 * bw, hip_w + 0.075 * bw, 0.1)]
    for side in ("l", "r"):
        bb += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"hip_{side}"], J[f"knee_{side}"], 0.082 * bw, 0.058 * bw, 6)]
        if not bare_legs:
            bb += [(x, y, z, r, r, r) for x, y, z, r in _chain(J[f"knee_{side}"], J[f"ankle_{side}"], 0.056 * bw, 0.045, 6)]
    if bottom == "skirt":
        bb = [(0.0, 0, J["pelvis"].z - 0.1, 0.14 * bw, hip_w + 0.1 * bw, 0.2)]
    bottom_obj = pk.blob(f"{name}_bottom", balls_w(bb), mat=pk.mat(f"{name}_bottom", bottom_color, "fabric", wear=1.3),
                         resolution=0.008 * s)
    # ---------------- shoes
    sb = []
    for side in ("l", "r"):
        a, t_ = J[f"ankle_{side}"], J[f"toe_{side}"]
        sb += [(x, y, z, r * 1.25, r, r * 0.8) for x, y, z, r in _chain(a + Vector((0.0, 0, -0.03)), t_, 0.05, 0.045, 4)]
    shoes = pk.blob(f"{name}_shoes", balls_w(sb), mat=pk.mat(f"{name}_shoes", shoes_color, "leather", wear=1.4), resolution=0.008 * s)
    parts = {}
    for o in (skin_obj, top_obj, bottom_obj, shoes):
        m = pk._as_mesh(o)
        parts[m.name] = m
    for nm in (f"{name}_top", f"{name}_bottom"):
        _wrinkles(parts[nm], 0.007 * s, 0.06 * s)
    # ---------------- face details
    eye_white = pk.mat(f"{name}_eye_white", "#e8e4dc", "ceramic", rough=0.08, wear=0)
    iris = pk.mat(f"{name}_iris", eye_color, "ceramic", rough=0.05, wear=0)
    brow = pk.mat(f"{name}_brows", hair_color, "fabric", wear=0)
    lip = pk.mat(f"{name}_lips", "#b8706a" if fem else "#a8706a", "skin")
    eyes = []
    for sg, tag in ((1, "l"), (-1, "r")):
        ec = W(H_(hc + Vector((0.074, sg * 0.032, 0.012))))
        pk.sphere(f"{name}_eye_{tag}", 0.0115 * s, tuple(ec), mat=eye_white, segments=24)
        ip = W(H_(hc + Vector((0.0845, sg * 0.032, 0.012))))
        pk.sphere(f"{name}_iris_{tag}", 0.0055 * s, tuple(ip), scale=(1, 1, 1), mat=iris, segments=16)
        eyes.append(tuple(ec))
        bp = W(H_(hc + Vector((0.083, sg * 0.034, 0.032))))
        pk.sphere(f"{name}_brow_{tag}", 0.02 * s, tuple(bp), scale=(0.25, 1.0, 0.18), rot=(0, 0, heading), mat=brow, segments=16)
    lp = W(H_(hc + Vector((0.083, 0, -0.052))))
    pk.sphere(f"{name}_lips", 0.022 * s, tuple(lp), scale=(0.35, 1.0, 0.3), rot=(0, 0, heading), mat=lip, segments=16)
    # ---------------- hair
    if hair != "bald":
        long_ = hair == "long"
        cap = [(*H_(hc + Vector((-0.012, 0, 0.03))), 0.1, 0.081, 0.1)]
        if long_:          # the hairstyle's volume: down the back and the sides to the shoulders
            for k in range(6):
                z = 0.0 - 0.05 * k
                cap.append((*H_(hc + Vector((-0.045 - 0.008 * k, 0, z))), 0.06, 0.085 + 0.006 * k, 0.05))
            for sg in (1, -1):
                for k in range(5):
                    cap.append((*H_(hc + Vector((-0.01 - 0.01 * k, sg * (0.075 + 0.006 * k), -0.02 - 0.05 * k))), 0.035, 0.025, 0.05))
        hc_obj = pk.blob(f"{name}_hair", balls_w(cap), mat=pk.mat(f"{name}_scalp", hair_color, "fabric", wear=0), resolution=0.006 * s)
        hm = pk._as_mesh(hc_obj)
        # strands only on the top / back of the head (not the face)
        co = np.array([v.co for v in hm.data.vertices])
        fwd = np.array((R @ Vector((1, 0, 0)))[:])
        rel = co - np.array(W(hc)[:])
        front = rel @ fwd
        up = rel[:, 2]
        wgt = np.clip((0.045 * s - front) / (0.03 * s), 0, 1) * np.clip((up + (0.4 if long_ else 0.01) * s) / (0.03 * s), 0, 1)
        vg = hm.vertex_groups.new(name="scalp")
        for i, wv in enumerate(wgt):
            if wv > 0:
                vg.add([i], float(wv), "REPLACE")
        frac = max(float((wgt > 0.5).mean()), 0.05)
        pk.hair(hm, length=(0.045 if long_ else 0.03) * s, count=int(9000 / frac), color=hair_color,
                color2=hair_color, root=0.0003 * s, children=5, spread=0.1, curl=0.15 if long_ else 0.1,
                gravity=2.5 if long_ else 0.6, kind="fur", seed=seed, density_group="scalp")
        # hide the scalp shell where there are no strands (face side)
        parts[hm.name] = hm
    return {"parts": parts, "hands": (tuple(W(J["hand_l"])), tuple(W(J["hand_r"]))), "head": tuple(W(hc)),
            "eyes": tuple(eyes), "chest": tuple(W(J["chest"]))}


# ----------------------------------------------------------------------------- general tools (water, fog, glass, steel)
def _scale_rgb(c, f):
    return (c[0] * f, c[1] * f, c[2] * f, 1.0)


def water(area=(-50, 50, 0, 200), z=0.0, kind="calm", color="#1d3a40", clarity=0.5, name="water"):
    """A water surface over area=(x0, x1, y0, y1) at height z: lakes, rivers, sea, harbours, puddles.
    kind calm (mirror-like, faint ripples), ripples (wind-ruffled) or waves (open water, real wave geometry near the
    camera). Reflections follow the Fresnel law (strong at grazing angles, weak looking down); colour = the water's
    body colour; clarity 0-1 = how much of the bottom shows through near the shore (put ground or rocks below z)."""
    x0, x1, y0, y1 = area
    sx, sy = abs(x1 - x0), abs(y1 - y0)
    sub = 0 if kind != "waves" else int(min(256, max(32, max(sx, sy) / 0.25)))
    o = pk.plane(name, (sx, sy), ((x0 + x1) / 2, (y0 + y1) / 2, z), subdiv=sub)
    if kind == "waves":
        tex = bpy.data.textures.new(f"{name}_waves", "CLOUDS")
        tex.noise_scale = 2.5
        tex.noise_depth = 2
        d = o.modifiers.new("waves", "DISPLACE")
        d.texture = tex
        d.texture_coords = "GLOBAL"
        d.strength = 0.35
        d.mid_level = 0.5
    m = bpy.data.materials.new(f"{name}_water")
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = pk._NT(nt)
    b = nt.nodes["Principled BSDF"]          # a standard Principled BSDF: scripts can still adjust it as usual
    pos = T.node("ShaderNodeTexCoord").outputs["Object"]
    scale = {"calm": 0.6, "ripples": 3.0, "waves": 1.2}.get(kind, 1.0)
    strength = {"calm": 0.05, "ripples": 0.25, "waves": 0.35}.get(kind, 0.2)
    wv = T.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL")
    T.link(pos, wv.inputs["Vector"])
    wv.inputs["Scale"].default_value = scale
    wv.inputs["Distortion"].default_value = 6.0
    wv.inputs["Detail"].default_value = 4.0
    h = T.math("ADD", T.math("MULTIPLY", wv.outputs["Fac"], 0.5), T.math("MULTIPLY", T.noise(pos, scale * 4, 6, 0.6), 0.5))
    bp = T.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = strength
    bp.inputs["Distance"].default_value = 0.02
    T.link(h, bp.inputs["Height"])
    T.link(bp.outputs["Normal"], b.inputs["Normal"])
    r0 = 0.015 if kind == "calm" else 0.05
    wind = T.noise(pos, 0.015, 3, 0.5, distortion=0.5)   # large wind patches: smooth and ruffled bands
    T.link(T.maprange(wind, 0.35, 0.65, r0, r0 * 4 + 0.04), b.inputs["Roughness"])
    b.inputs["Base Color"].default_value = _scale_rgb(pk.rgb(color), 0.35)
    b.inputs["IOR"].default_value = 1.333
    b.inputs["Transmission Weight"].default_value = max(0.0, min(1.0, float(clarity))) * 0.6
    o.data.materials.append(m)
    o["clean"] = True
    return o


def fog(visibility=800.0, color="#dfe5ea", height=None, area=None, glow=0.3, density=None, name="fog"):
    """Volumetric fog / mist / haze in the air that the light really scatters in (sun shafts, mist in valleys or
    over water, smoky interiors). density per metre (0.002 light haze over km, 0.02 mist, 0.1 thick fog);
    height = thickness of a ground-hugging layer in metres (None = uniform); area=(x0, x1, y0, y1, z0, z1) limits it
    (default: 600 m around the origin up to 150 m). glow = forward scattering (0 = even, 0.6 = bright halo
    around the sun or lamps). visibility = how far one can see through it in metres (3000 light haze, 800 mist,
    200 thick fog, 50 dense smoke); density per metre overrides it (density ~ 3 / visibility). Volumes make the render
    slower: keep the area tight."""
    x0, x1, y0, y1, z0, z1 = area or (-300, 300, -300, 300, -1, 150)
    o = pk.box(name, (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
               bevel=0)
    m = bpy.data.materials.new(f"{name}_volume")
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = pk._NT(nt)
    out = nt.nodes["Material Output"]
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = T.node("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = pk.rgb(color, lo=0.2, hi=1.0)
    vol.inputs["Anisotropy"].default_value = float(glow)
    dens = float(density) if density is not None else 3.0 / max(float(visibility), 1.0)
    if height:
        z = T.node("ShaderNodeSeparateXYZ")
        T.link(T.node("ShaderNodeTexCoord").outputs["Object"], z.inputs[0])
        zz = T.math("ADD", z.outputs["Z"], (z1 - z0) / 2)                 # height above the box bottom
        f = T.maprange(zz, 0.0, float(height), 1.0, 0.0)
        n = T.maprange(T.noise(T.node("ShaderNodeTexCoord").outputs["Object"], 0.05, 3, 0.5), 0.3, 0.7, 0.6, 1.3)
        T.link(T.math("MULTIPLY", T.math("MULTIPLY", f, n), dens), vol.inputs["Density"])
    else:
        vol.inputs["Density"].default_value = dens
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    o.data.materials.append(m)
    o.visible_shadow = False
    bpy.context.scene.cycles.volume_step_rate = 4.0
    bpy.context.scene.cycles.volume_max_steps = 256
    return o


def _beam(bm, a, b, r):
    """Square-section prism from a to b (half-width r) added to bmesh bm."""
    a, b = Vector(a), Vector(b)
    ax = b - a
    if ax.length < 1e-6:
        return
    u = ax.normalized()
    t = u.cross(Vector((0, 0, 1)))
    if t.length < 1e-3:
        t = u.cross(Vector((1, 0, 0)))
    t.normalize()
    w = u.cross(t).normalized()
    ring = [t * r + w * r, -t * r + w * r, -t * r - w * r, t * r - w * r]
    va = [bm.verts.new(a + c) for c in ring]
    vb = [bm.verts.new(b + c) for c in ring]
    for i in range(4):
        bm.faces.new((va[i], va[(i + 1) % 4], vb[(i + 1) % 4], vb[i]))
    bm.faces.new(list(reversed(va)))
    bm.faces.new(vb)


def truss(name, p0, p1, width=1.0, depth=None, panels=None, member=0.04, kind="warren", sides=4, mat=None):
    """Steel lattice girder from p0 to p1 (bridges, towers, cranes, pylons, roof trusses, gantries): width x depth
    cross-section (depth defaults to width), panels = number of bays (default ~ length / width), member = half-size of
    the bars in metres. kind warren (zig-zag diagonals), pratt (posts + diagonals) or x (crossed diagonals).
    sides 4 = box truss, 2 = flat truss in the vertical plane through p0-p1. Returns one mesh object."""
    p0, p1 = Vector(p0), Vector(p1)
    ax = p1 - p0
    L = ax.length
    u = ax.normalized()
    side = u.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        side = u.cross(Vector((1, 0, 0)))
    side.normalize()
    upv = side.cross(u).normalized()
    wd, dp = float(width), float(depth if depth is not None else width)
    n = int(panels or max(2, round(L / max(wd, dp, 0.1))))
    if sides == 2:
        corners = [upv * dp / 2, -upv * dp / 2]
        faces = [(0, 1)]
    else:
        corners = [side * wd / 2 + upv * dp / 2, -side * wd / 2 + upv * dp / 2, -side * wd / 2 - upv * dp / 2,
                   side * wd / 2 - upv * dp / 2]
        faces = [(0, 1), (1, 2), (2, 3), (3, 0)]
    pt = lambda i, c: p0 + u * (L * i / n) + corners[c]  # noqa: E731
    bm = bmesh.new()
    r = float(member)
    for c in range(len(corners)):
        _beam(bm, pt(0, c), pt(n, c), r * 1.4)                   # chords, a little heavier
    for i in range(n + 1):
        for a, b in faces:
            if kind in ("pratt", "x") or i in (0, n):
                _beam(bm, pt(i, a), pt(i, b), r * 0.9)           # posts
    for i in range(n):
        for a, b in faces:
            if kind == "x":
                _beam(bm, pt(i, a), pt(i + 1, b), r * 0.7)
                _beam(bm, pt(i, b), pt(i + 1, a), r * 0.7)
            elif kind == "pratt":
                _beam(bm, pt(i, a), pt(i + 1, b), r * 0.7) if i < n / 2 else _beam(bm, pt(i + 1, a), pt(i, b), r * 0.7)
            else:
                (_beam(bm, pt(i, a), pt(i + 1, b), r * 0.8) if i % 2 == 0 else _beam(bm, pt(i, b), pt(i + 1, a), r * 0.8))
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = False
    o = bpy.data.objects.new(str(name), me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(mat or pk.mat(f"{name}_steel", "#6d6f70", "paint", wear=1.2))
    return o


def cable(name, p0, p1, sag=0.03, radius=0.02, mat=None, points=24):
    """A hanging cable / wire / rope between p0 and p1 (power lines, bridge main cables and hangers, rigging, washing
    lines): sag = dip at the middle as a fraction of the span (0 = taut, 0.1 = slack)."""
    p0, p1 = Vector(p0), Vector(p1)
    L = (p1 - p0).length
    pts = []
    for i in range(points + 1):
        t = i / points
        p = p0.lerp(p1, t)
        p.z -= 4 * float(sag) * L * t * (1 - t)
        pts.append(tuple(p))
    return pk.tube(name, pts, float(radius), mat=mat or pk.mat(f"{name}_steel", "#3c3d3e", "metal", rough=0.45, wear=1.0),
                   resolution=4)


def glazing(name, size=(4.0, 3.0), loc=(0, 0, 0), rot=(0, 0, 0), pane=(0.6, 0.8), frame=0.035, frame_color="#e8e8e4",
            tint="#e9f2ef", dirt=0.6, frame_mat=None):
    """A glazed wall or roof panel (greenhouses, conservatories, station and mall roofs, office facades, shop fronts):
    size (w, h) in its local XY plane (rot=(90, 0, 0) stands it up facing -y), pane = (w, h) of one glass pane,
    frame = half-width of the mullions; thin-glass shading (reflections at grazing angles, see-through head-on),
    dirt 0-2 = streaks and grime on the glass. Returns the glass object; the frame is name + "_frame"."""
    w, h = size
    g = pk.plane(name, (w, h), loc, rot)
    m = bpy.data.materials.new(f"{name}_glass")
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = pk._NT(nt)
    out = nt.nodes["Material Output"]
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    fr = T.node("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.52
    tr = T.node("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = pk.rgb(tint, lo=0.3, hi=0.98)
    gl = T.node("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.03
    pos = T.node("ShaderNodeTexCoord").outputs["Object"]
    grime = T.maprange(T.noise(pos, 3.0, 8, 0.65, distortion=1.5), 0.45, 0.8, 0.0, min(0.6, 0.3 * float(dirt)))
    dr = T.node("ShaderNodeBsdfDiffuse")
    dr.inputs["Color"].default_value = pk.rgb("#8a8676")
    m1 = T.node("ShaderNodeMixShader")
    nt.links.new(fr.outputs[0], m1.inputs["Fac"])
    nt.links.new(tr.outputs[0], m1.inputs[1])
    nt.links.new(gl.outputs[0], m1.inputs[2])
    m2 = T.node("ShaderNodeMixShader")
    T.link(grime, m2.inputs["Fac"])
    nt.links.new(m1.outputs[0], m2.inputs[1])
    nt.links.new(dr.outputs[0], m2.inputs[2])
    nt.links.new(m2.outputs[0], out.inputs["Surface"])
    g.data.materials.append(m)
    g["clean"] = True
    bm = bmesh.new()
    pw, ph = pane
    nx, ny = max(1, round(w / pw)), max(1, round(h / ph))
    r = float(frame)
    for i in range(nx + 1):
        x = -w / 2 + w * i / nx
        _beam(bm, (x, -h / 2, 0), (x, h / 2, 0), r)
    for j in range(ny + 1):
        y = -h / 2 + h * j / ny
        _beam(bm, (-w / 2, y, 0), (w / 2, y, 0), r * 0.8)
    me = bpy.data.meshes.new(f"{name}_frame")
    bm.to_mesh(me)
    bm.free()
    fo = bpy.data.objects.new(f"{name}_frame", me)
    bpy.context.scene.collection.objects.link(fo)
    fo.location = g.location
    fo.rotation_euler = g.rotation_euler
    me.materials.append(frame_mat or pk.mat(f"{name}_frame_paint", frame_color, "paint", wear=1.0))
    return g

"""photokit_parts: textured building blocks with real geometry and patterned photographic materials.

Every part is parametric (the script decides size, shape, placement, material and colour); none is a fixed template of a
whole object. Patterns are laid out in metres through metric UVs (uv_metric), so a brick is a brick-sized brick on any
wall, at any angle.

Buildings: surface, uv_metric, wall, roof, window, door, planks, railing.
Machines and vehicles: panel, wheel, loft, fin, ladder, lamp, sign.
Nature and weather: rock, snow_cover, reeds.
"""
from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Vector

import photokit as pk

__all__ = ["surface", "uv_metric", "wall", "roof", "window", "door", "planks", "railing", "panel", "wheel", "loft",
           "fin", "ladder", "lamp", "sign", "rock", "snow_cover", "reeds"]

UP = Vector((0.0, 0.0, 1.0))


# ----------------------------------------------------------------------------- metric UVs
def uv_metric(obj, scale=1.0):
    """Planar UVs in metres on every face (u along the face's horizontal direction, v up the face / up the slope),
    so surface() patterns keep their real size on any mesh. Parts call it themselves; call it on your own meshes."""
    me = obj.data
    if not hasattr(me, "polygons"):
        return obj
    uv = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
    verts, loops, s = me.vertices, me.loops, float(scale)
    for poly in me.polygons:
        n = poly.normal
        if abs(n.z) > 0.97:
            e1, e2 = Vector((1, 0, 0)), Vector((0, 1 if n.z > 0 else -1, 0))
        else:
            e1 = UP.cross(n).normalized()
            e2 = n.cross(e1).normalized()
        for li in poly.loop_indices:
            co = verts[loops[li].vertex_index].co
            uv.data[li].uv = (co.dot(e1) / s, co.dot(e2) / s)
    return obj


def _cyl_uv(obj, r_base):
    """UVs for surfaces of revolution about local z: u = arc length at the base radius, v = length along the profile."""
    me = obj.data
    uv = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            a = math.atan2(co.y, co.x)
            r = math.hypot(co.x, co.y)
            uv.data[li].uv = (a * r_base, math.hypot(r_base - r, co.z))
    return obj


# ----------------------------------------------------------------------------- patterned materials
_SURF = {   # kind: (colour, second colour, roughness, metallic, bump distance in metres)
    "brick":        ("#8b4a36", "#b8b0a2", 0.85, 0.0, 0.006),   # stretcher-bond bricks, mortar = colour2
    "stone":        ("#a39b8c", "#c2bbae", 0.80, 0.0, 0.010),   # cut stone blocks (ashlar)
    "fieldstone":   ("#8a8275", "#aaa395", 0.85, 0.0, 0.020),   # irregular rubble stones
    "siding":       ("#e8e4da", None,      0.55, 0.0, 0.012),   # horizontal lap boards (clapboard)
    "board_batten": ("#7d2f25", None,      0.75, 0.0, 0.010),   # vertical boards with battens
    "planks":       ("#8c6b4a", "#2b2118", 0.65, 0.0, 0.004),   # boards with seams (floors, decks as a texture)
    "wood":         ("#7a5a3c", None,      0.60, 0.0, 0.002),   # plain wood with grain along v
    "corrugated":   ("#a4a9ac", "#7a4a2a", 0.45, 0.7, 0.012),   # corrugated sheet, colour2 = rust
    "concrete":     ("#a39f97", "#77746e", 0.90, 0.0, 0.004),   # cast panels with joints
    "stucco":       ("#d9d0c1", None,      0.90, 0.0, 0.003),   # render / plaster
    "tiles":        ("#a6543b", None,      0.60, 0.0, 0.015),   # clay roof tiles
    "slate":        ("#4a4f56", None,      0.50, 0.0, 0.008),
    "shingles":     ("#433f3b", None,      0.88, 0.0, 0.008),   # asphalt shingles
    "metal_roof":   ("#5c6870", "#7a4a2a", 0.40, 0.7, 0.010),   # standing-seam sheet metal
    "copper":       ("#5d9a85", "#6b4a32", 0.55, 0.25, 0.006),  # green patina, colour2 = bare copper
    "thatch":       ("#9f8352", "#5c4a2c", 0.95, 0.0, 0.030),
}


def _sc(c, f):
    return (min(c[0] * f, 1.0), min(c[1] * f, 1.0), min(c[2] * f, 1.0), 1.0)


def _brick(T, vec, w, h, mortar, c1, c2, cm, offset=0.5, bias=0.0):
    br = T.node("ShaderNodeTexBrick", offset=offset, offset_frequency=2)
    T.link(vec, br.inputs["Vector"])
    for k, v in (("Scale", 1.0), ("Brick Width", w), ("Row Height", h), ("Mortar Size", mortar),
                 ("Mortar Smooth", 0.15), ("Bias", bias)):
        br.inputs[k].default_value = v
    br.inputs["Color1"].default_value, br.inputs["Color2"].default_value, br.inputs["Mortar"].default_value = c1, c2, cm
    return br.outputs["Color"], br.outputs["Fac"]


def _frac(T, x, period):
    """0..1 position inside each period of x."""
    return T.math("DIVIDE", T.math("FLOORED_MODULO", x, period), period)


def _stretch(T, vec, sx, sy):
    vm = T.node("ShaderNodeVectorMath", operation="MULTIPLY")
    T.link(vec, vm.inputs[0])
    vm.inputs[1].default_value = (sx, sy, 1.0)
    return vm.outputs["Vector"]


def _pattern(T, kind, vec, U, V, base, alt, mid, fine):
    """-> (colour, height 0-1) of the pattern."""
    one = lambda x: T.math("SUBTRACT", 1.0, x)  # noqa: E731
    if kind == "brick":
        col, fac = _brick(T, vec, 0.225, 0.075, 0.010, base, _sc(base, 0.78), alt)
        return col, T.math("ADD", one(fac), T.math("MULTIPLY", fine, 0.15))
    if kind == "stone":
        col, fac = _brick(T, vec, 0.62, 0.31, 0.012, base, _sc(base, 0.86), alt)
        return col, T.math("ADD", T.math("MULTIPLY", one(fac), 0.8), T.math("MULTIPLY", mid, 0.2))
    if kind == "fieldstone":
        v2 = _stretch(T, vec, 1.0, 1.5)
        ed = T.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE")
        T.link(v2, ed.inputs["Vector"])
        ed.inputs["Scale"].default_value = 3.2
        cell = T.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1")
        T.link(v2, cell.inputs["Vector"])
        cell.inputs["Scale"].default_value = 3.2
        sepc = T.node("ShaderNodeSeparateColor")
        T.link(cell.outputs["Color"], sepc.inputs[0])
        stone = T.mix(sepc.outputs["Red"], base, _sc(base, 0.68))
        m = T.maprange(ed.outputs["Distance"], 0.015, 0.05, 1.0, 0.0)
        return T.mix(m, stone, alt), T.math("ADD", one(m), T.math("MULTIPLY", mid, 0.3))
    if kind == "siding":
        col, _ = _brick(T, vec, 3.6, 0.18, 0.002, base, _sc(base, 0.93), _sc(base, 0.6), offset=0.37)
        vr = _frac(T, V, 0.18)
        shade = T.maprange(vr, 0.0, 0.07, 0.62, 1.0)                    # shadow under each board's lip
        return T.mix(1.0, col, _gray(T, shade), blend="MULTIPLY"), one(vr)
    if kind == "board_batten":
        sw = T.node("ShaderNodeCombineXYZ")
        T.link(V, sw.inputs["X"])
        T.link(U, sw.inputs["Y"])
        col, _ = _brick(T, sw.outputs["Vector"], 3.0, 0.30, 0.003, base, _sc(base, 0.9), _sc(base, 0.5), offset=0.41)
        ur = _frac(T, U, 0.30)
        bat = T.math("MULTIPLY", T.maprange(ur, 0.0, 0.02, 0, 1), T.maprange(ur, 0.18, 0.2, 1, 0))
        return col, T.math("ADD", bat, T.math("MULTIPLY", fine, 0.2))
    if kind == "planks":
        col, fac = _brick(T, vec, 1.8, 0.145, 0.006, base, _sc(base, 0.8), alt, offset=0.37)
        grain = T.noise(_stretch(T, vec, 1.5, 30.0), 4.0, 6, 0.6)
        col = T.mix(T.maprange(grain, 0.3, 0.7, 0, 0.35), col, _sc(base, 0.6))
        return col, T.math("ADD", one(fac), T.math("MULTIPLY", grain, 0.2))
    if kind == "wood":
        grain = T.noise(_stretch(T, vec, 25.0, 1.5), 3.0, 8, 0.6, distortion=1.5)
        return T.mix(T.maprange(grain, 0.3, 0.7, 0, 0.45), base, _sc(base, 0.6)), grain
    if kind == "corrugated":
        wave = T.math("SINE", T.math("MULTIPLY", U, 2 * math.pi / 0.076))
        return base, T.math("ADD", T.math("MULTIPLY", wave, 0.5), 0.5)
    if kind == "concrete":
        col, fac = _brick(T, vec, 2.4, 1.2, 0.012, base, _sc(base, 0.94), alt, offset=0.0)
        return col, T.math("ADD", one(fac), T.math("MULTIPLY", fine, 0.25))
    if kind == "stucco":
        return T.mix(T.maprange(mid, 0.3, 0.7, 0, 0.5), base, _sc(base, 0.88)), fine
    if kind == "tiles":
        col, fac = _brick(T, vec, 0.22, 0.25, 0.004, base, _sc(base, 0.78), _sc(base, 0.4))
        barrel = T.math("ABSOLUTE", T.math("SINE", T.math("MULTIPLY", U, math.pi / 0.22)))
        lap = one(_frac(T, V, 0.25))
        return col, T.math("ADD", T.math("MULTIPLY", barrel, 0.55), T.math("MULTIPLY", lap, 0.45))
    if kind == "slate":
        col, fac = _brick(T, vec, 0.30, 0.20, 0.004, base, _sc(base, 0.78), _sc(base, 0.4))
        return col, T.math("ADD", T.math("MULTIPLY", one(_frac(T, V, 0.20)), 0.7), T.math("MULTIPLY", fine, 0.3))
    if kind == "shingles":
        col, fac = _brick(T, vec, 0.33, 0.14, 0.006, base, _sc(base, 0.72), _sc(base, 0.35))
        return col, T.math("ADD", T.math("MULTIPLY", one(_frac(T, V, 0.14)), 0.6), T.math("MULTIPLY", fine, 0.4))
    if kind in ("metal_roof", "copper"):
        ur = _frac(T, U, 0.45)
        seam = T.maprange(T.math("ABSOLUTE", T.math("SUBTRACT", ur, 0.5)), 0.47, 0.5, 0, 1)
        col = base if kind == "metal_roof" else T.mix(T.maprange(mid, 0.55, 0.75, 0, 0.8), base, alt)
        return col, seam
    if kind == "thatch":
        fib = T.noise(_stretch(T, vec, 45.0, 1.2), 3.0, 6, 0.7)
        course = one(_frac(T, V, 0.30))
        return T.mix(T.maprange(fib, 0.3, 0.7, 0, 1), base, alt), T.math("ADD", T.math("MULTIPLY", fib, 0.6),
                                                                         T.math("MULTIPLY", course, 0.4))
    raise ValueError(kind)


def _gray(T, v):
    c = T.node("ShaderNodeCombineColor")
    for i in range(3):
        T.link(v, c.inputs[i])
    return c.outputs["Color"]


def surface(name, kind="brick", color=None, color2=None, scale=1.0, wear=1.0, streaks=0.4):
    """Patterned photographic material laid out in metres (needs metric UVs: parts have them, uv_metric(obj) adds them
    to your own meshes). kind: brick, stone, fieldstone, siding, board_batten, planks, wood, corrugated, concrete,
    stucco (walls) or tiles, slate, shingles, metal_roof, copper, thatch (roofs). color2 = mortar / joints / rust /
    patina accent; scale multiplies the pattern size; wear 0-2 = colour variation, dirt in crevices, rougher;
    streaks 0-1 = rain and rust streaks running down."""
    if kind not in _SURF:
        raise ValueError(f"surface(): unknown kind {kind!r}; use one of {', '.join(_SURF)}")
    c1, c2, rough, metal, bdist = _SURF[kind]
    base = pk.rgb(color or c1, hi=0.92)
    alt = pk.rgb(color2 or c2 or c1)
    w = max(0.0, float(wear))
    s = 1.0 / max(float(scale), 1e-3)
    m = bpy.data.materials.new(str(name))
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = pk._NT(nt)
    b = nt.nodes["Principled BSDF"]
    b.inputs["Metallic"].default_value = metal
    uvn = T.node("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    vec = _stretch(T, uvn.outputs["UV"], s, s)
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(vec, sep.inputs[0])
    U, V = sep.outputs["X"], sep.outputs["Y"]
    big = T.noise(vec, 0.6, 5, 0.55)
    mid = T.noise(vec, 5.0, 8, 0.6)
    fine = T.noise(vec, 70.0, 6, 0.65)
    col, h = _pattern(T, kind, vec, U, V, base, alt, mid, fine)
    if w > 0:   # weathering: blotches, then dirt in crevices
        f = T.maprange(big, 0.3, 0.7, 1 - 0.18 * w, 1 + 0.08 * w)
        col = T.mix(1.0, col, _gray(T, f), blend="MULTIPLY")
        ao = T.node("ShaderNodeAmbientOcclusion", samples=8, only_local=False)
        ao.inputs["Distance"].default_value = 0.12
        col = T.mix(T.maprange(ao.outputs["AO"], 0.4, 1.0, min(0.5 * w, 0.85), 0.0), col, _sc(base, 0.3))
    if streaks and float(streaks) > 0:  # rain / rust streaks running down
        st = T.noise(_stretch(T, vec, 7.0, 0.35), 2.0, 4, 0.5)
        k = T.maprange(st, 0.52, 0.75, 0.0, 0.45 * float(streaks))
        col = T.mix(k, col, alt if kind in ("corrugated", "metal_roof") else _sc(base, 0.45))
    T.link(col, b.inputs["Base Color"])
    T.link(T.maprange(mid, 0.3, 0.7, max(0.02, rough - 0.12 * w), min(1.0, rough + 0.12 * w)), b.inputs["Roughness"])
    bp = T.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.9
    bp.inputs["Distance"].default_value = bdist
    T.link(h, bp.inputs["Height"])
    T.link(bp.outputs["Normal"], b.inputs["Normal"])
    return m


# ----------------------------------------------------------------------------- mesh helpers
def _prism(bm, a, b, hw, hd, up=UP):
    """Rectangular bar from a to b: half-width hw across (horizontal), half-depth hd (the other axis)."""
    a, b = Vector(a), Vector(b)
    t = b - a
    if t.length < 1e-6:
        return
    t.normalize()
    upv = Vector(up)
    s1 = t.cross(upv)
    if s1.length < 1e-4:
        s1 = t.cross(Vector((1, 0, 0)) if abs(t.x) < 0.9 else Vector((0, 1, 0)))
    s1.normalize()
    s2 = s1.cross(t).normalized()
    ring = [s1 * hw + s2 * hd, -s1 * hw + s2 * hd, -s1 * hw - s2 * hd, s1 * hw - s2 * hd]
    va = [bm.verts.new(a + c) for c in ring]
    vb = [bm.verts.new(b + c) for c in ring]
    for i in range(4):
        bm.faces.new((va[i], va[(i + 1) % 4], vb[(i + 1) % 4], vb[i]))
    bm.faces.new(list(reversed(va)))
    bm.faces.new(vb)


def _slab(bm, outline_xz, y0, y1):
    """Prism of a polygon in the XZ plane between y0 and y1 (outline counter-clockwise seen from -y)."""
    f = [bm.verts.new((x, y0, z)) for x, z in outline_xz]
    k = [bm.verts.new((x, y1, z)) for x, z in outline_xz]
    n = len(outline_xz)
    bm.faces.new(f)
    bm.faces.new(list(reversed(k)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((f[i], k[i], k[j], f[j]))


def _finish(name, bm, mats, loc=(0, 0, 0), rot=(0, 0, 0), uv=True, parent=None):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = False
    o = bpy.data.objects.new(str(name), me)
    pk._link(o)
    o.location = tuple(loc)
    o.rotation_euler = pk._rot(rot)
    for m in (mats if isinstance(mats, (list, tuple)) else [mats]):
        me.materials.append(m)
    if uv:
        uv_metric(o)
    if parent is not None:
        o.parent = parent
    return o


def _root(name, loc, rot, parent=None):
    r = bpy.data.objects.new(str(name), None)
    pk._link(r)
    r.location = tuple(loc)
    r.rotation_euler = pk._rot(rot)
    if parent is not None:
        r.parent = parent
    return r


def _outline(w, h, shape, n=18):
    """Opening outline in the XZ plane, bottom centre at the origin: rect, arch (round head) or round."""
    if shape == "round":
        r = min(w, h) / 2
        return [(r * math.cos(2 * math.pi * i / (2 * n)), h / 2 + r * math.sin(2 * math.pi * i / (2 * n)))
                for i in range(2 * n)]
    if shape == "arch":
        spring = max(0.0, h - w / 2)
        pts = [(-w / 2, 0.0), (w / 2, 0.0)]
        pts += [(w / 2 * math.cos(math.pi * i / n), spring + w / 2 * math.sin(math.pi * i / n)) for i in range(n + 1)]
        return pts
    return [(-w / 2, 0.0), (w / 2, 0.0), (w / 2, h), (-w / 2, h)]


def _top_at(x, w, h, shape):
    if shape == "arch":
        spring = max(0.0, h - w / 2)
        return spring + math.sqrt(max(0.0, (w / 2) ** 2 - x * x))
    if shape == "round":
        r = min(w, h) / 2
        return h / 2 + math.sqrt(max(0.0, r * r - x * x))
    return h


def _thin_glass(name, tint="#e9f2ef", dirt=0.5, kind="clear"):
    m = bpy.data.materials.new(name)
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = pk._NT(nt)
    out = nt.nodes["Material Output"]
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    fr = T.node("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.52
    tr = T.node("ShaderNodeBsdfTransparent")
    gl = T.node("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.03 if kind != "frosted" else 0.35
    uvn = T.node("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    pos = uvn.outputs["UV"]
    m1 = T.node("ShaderNodeMixShader")
    if kind == "stained":
        cell = T.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1")
        T.link(pos, cell.inputs["Vector"])
        cell.inputs["Scale"].default_value = 12.0
        sepc = T.node("ShaderNodeSeparateColor")
        T.link(cell.outputs["Color"], sepc.inputs[0])
        ramp = T.node("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT"
        stops = [(0.0, "#8e1b1b"), (0.2, "#1c3f8a"), (0.4, "#c79a1e"), (0.6, "#2f6b3a"), (0.8, "#5a2a78")]
        el = ramp.color_ramp.elements
        for i, (p, c) in enumerate(stops):
            e = el[i] if i < len(el) else el.new(p)
            e.position, e.color = p, pk.rgb(c, lo=0.02, hi=0.9)
        T.link(sepc.outputs["Red"], ramp.inputs["Fac"])
        T.link(ramp.outputs["Color"], tr.inputs["Color"])
        lead = T.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE")
        T.link(pos, lead.inputs["Vector"])
        lead.inputs["Scale"].default_value = 12.0
        leadm = T.maprange(lead.outputs["Distance"], 0.01, 0.03, 1.0, 0.0)
    else:
        tr.inputs["Color"].default_value = pk.rgb(tint, lo=0.3, hi=0.98) if kind != "dark" else (0.12, 0.13, 0.14, 1)
        leadm = None
    nt.links.new(fr.outputs[0], m1.inputs["Fac"])
    nt.links.new(tr.outputs[0], m1.inputs[1])
    nt.links.new(gl.outputs[0], m1.inputs[2])
    shader = m1.outputs[0]
    grime_amt = min(0.7, 0.35 * float(dirt)) + (0.5 if kind == "frosted" else 0.0)
    if grime_amt > 0 or leadm is not None:
        dr = T.node("ShaderNodeBsdfDiffuse")
        dr.inputs["Color"].default_value = pk.rgb("#8a8676" if kind != "frosted" else "#dfe3e2")
        g = T.maprange(T.noise(pos, 3.0, 8, 0.65, distortion=1.5), 0.45, 0.8, 0.0, grime_amt)
        if leadm is not None:
            dr.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1)
            g = T.math("MAXIMUM", g, leadm)
        m2 = T.node("ShaderNodeMixShader")
        T.link(g, m2.inputs["Fac"])
        nt.links.new(shader, m2.inputs[1])
        nt.links.new(dr.outputs[0], m2.inputs[2])
        shader = m2.outputs[0]
    nt.links.new(shader, out.inputs["Surface"])
    return m


# ----------------------------------------------------------------------------- wall
def _gambrel(half, pitch_upper):
    r1 = 0.4 * half
    z1 = r1 * math.tan(math.radians(60))
    z2 = z1 + (half - r1) * math.tan(math.radians(pitch_upper))
    return r1, z1, z2


def wall(name, p0, p1, height=3.0, thickness=0.25, z=0.0, kind="brick", color=None, color2=None, top="flat",
         pitch=40.0, openings=(), scale=1.0, wear=1.0, streaks=0.4, mat=None, ends=True):
    """A wall standing on the ground line from p0 to p1 ((x, y) in metres; its outside faces the right-hand side when
    walking from p0 to p1), `height` to the eaves, base at z. kind = surface() pattern (brick, stone, fieldstone,
    siding, board_batten, corrugated, concrete, stucco, ...). top flat, gable (triangle to a peak, pitch in degrees),
    gambrel (barn profile, pitch = upper slope) or shed (rising towards p1) - match roof() to it.
    openings = list of dicts: at (distance of the opening's centre from p0), z (sill height above the base), w, h,
    shape rect / arch / round, fill window / door / None (an empty hole), and any window() / door() arguments.
    Holes are really cut, windows and doors are set into them. For a building list its corners counter-clockwise
    seen from above and run one wall along each side (ends=True lengthens each wall by half its thickness so the
    corners close). Returns the wall object."""
    a = Vector((float(p0[0]), float(p0[1]), 0.0))
    b = Vector((float(p1[0]), float(p1[1]), 0.0))
    L = (b - a).length
    if L < 1e-3:
        raise ValueError("wall(): p0 and p1 are the same point")
    h, t = float(height), float(thickness)
    tp = math.tan(math.radians(float(pitch)))
    e = t / 2 if ends else 0.0
    dz = 0.05     # sloped tops stay just under the roof surface (roof() covers them)
    if top == "gable":
        prof = [(-e, 0), (L + e, 0), (L + e, h - dz), (L / 2, h + L / 2 * tp - dz), (-e, h - dz)]
    elif top == "gambrel":
        r1, z1, z2 = _gambrel(L / 2, float(pitch))
        prof = [(-e, 0), (L + e, 0), (L + e, h - dz), (L - r1, h + z1 - dz), (L / 2, h + z2 - dz), (r1, h + z1 - dz),
                (-e, h - dz)]
    elif top == "shed":
        prof = [(-e, 0), (L + e, 0), (L + e, h + L * tp - dz), (-e, h - dz)]
    else:
        prof = [(-e, 0), (L + e, 0), (L + e, h), (-e, h)]
    bm = bmesh.new()
    _slab(bm, prof, -t / 2, t / 2)
    o = _finish(name, bm, mat or surface(f"{name}_{kind}", kind, color, color2, scale, wear, streaks),
                (a.x, a.y, float(z)), (0, 0, 0))
    o.rotation_euler = (0, 0, math.atan2(b.y - a.y, b.x - a.x))
    if openings:
        cut = bmesh.new()
        for i, op in enumerate(openings):
            op = dict(op) if isinstance(op, dict) else dict(zip(("at", "z", "w", "h"), op))
            at, oz = float(op.pop("at", L / 2)), float(op.pop("z", 0.0))
            ow, oh = float(op.pop("w", 1.0)), float(op.pop("h", 1.5))
            shape, fill = op.pop("shape", "rect"), op.pop("fill", "window")
            ol = [(x + at, zz + oz) for x, zz in _outline(ow, oh, shape)]
            if oz <= 0.01:      # a door reaching the ground: cut below the base too
                ol = [(x, zz if zz > oz + 1e-6 else -0.05) for x, zz in ol]
            _slab(cut, ol, -t / 2 - 0.05, t / 2 + 0.05)
            if fill == "window":
                window(f"{name}_window_{i}", (ow, oh), (at, -t / 2 + 0.05, oz), shape=shape, parent=o,
                       backing_depth=t, **op)
            elif fill == "door":
                door(f"{name}_door_{i}", (ow, oh), (at, -t / 2 + 0.06, oz), shape=shape, parent=o, **op)
        bmesh.ops.recalc_face_normals(cut, faces=cut.faces)
        cme = bpy.data.meshes.new(f"{name}_openings")
        cut.to_mesh(cme)
        cut.free()
        co = bpy.data.objects.new(f"{name}_openings", cme)
        pk._link(co)
        co.parent = o
        for k in ("visible_camera", "visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission",
                  "visible_volume_scatter"):
            setattr(co, k, False)
        co.display_type = "WIRE"
        mod = o.modifiers.new("openings", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.object = co
    return o


# ----------------------------------------------------------------------------- window
def window(name, size=(1.0, 1.5), loc=(0, 0, 0), rot=(0, 0, 0), shape="rect", panes=(2, 2), frame=0.06, depth=0.08,
           color="#efece4", glass="clear", sill=True, sill_color="#cfc9bd", backing=True, dirt=0.5, parent=None,
           backing_depth=0.25):
    """A window: frame, mullions dividing it into panes=(columns, rows), thin glass (glass clear, dirty, dark,
    frosted or stained), a sill and a dark interior behind it. size (w, h); loc = bottom centre of the opening,
    facing -y (rot turns it); shape rect, arch or round. Inside wall(openings=...) it is placed for you."""
    w, h = float(size[0]), float(size[1])
    root = _root(name, loc, rot, parent)
    ol = _outline(w, h, shape)
    fr = float(frame)
    bm = bmesh.new()
    n = len(ol)
    for i in range(n):
        p, q = ol[i], ol[(i + 1) % n]
        _prism(bm, (p[0], depth / 2, p[1]), (q[0], depth / 2, q[1]), fr / 2, depth / 2, up=(0, 1, 0))
    nx, ny = (int(panes[0]), int(panes[1])) if isinstance(panes, (tuple, list)) else (int(panes), int(panes))
    spring = h if shape == "rect" else (max(0.0, h - w / 2) if shape == "arch" else h)
    for k in range(1, nx):
        x = -w / 2 + w * k / nx
        _prism(bm, (x, depth / 2, 0), (x, depth / 2, _top_at(x, w, h, shape)), fr * 0.3, depth * 0.4, up=(0, 1, 0))
    lo = 0.0 if shape != "round" else h / 2 - min(w, h) / 2
    for j in range(1, ny):
        zz = lo + (spring - lo) * j / ny if shape != "round" else h / 2
        half = w / 2 if shape != "round" else math.sqrt(max(0.0, (min(w, h) / 2) ** 2 - (zz - h / 2) ** 2))
        _prism(bm, (-half, depth / 2, zz), (half, depth / 2, zz), fr * 0.3, depth * 0.4, up=(0, 1, 0))
    fmat = pk.mat(f"{name}_frame", color, "paint", wear=1.0)
    _finish(f"{name}_frame", bm, fmat, parent=root)
    gm = bmesh.new()
    gm.faces.new([gm.verts.new((x, depth / 2, z)) for x, z in ol])
    _finish(f"{name}_glass", gm, _thin_glass(f"{name}_glass", dirt=float(dirt) if glass != "clear" else 0.3 * float(dirt),
                                             kind=glass if glass in ("stained", "dark", "frosted") else "clear"),
            parent=root)
    if backing:
        bk = bmesh.new()
        bk.faces.new([bk.verts.new((x, depth / 2 + max(0.3, float(backing_depth)), z)) for x, z in ol])
        dm = pk.mat(f"{name}_interior", "#1b1a18", "fabric", wear=1.5)
        _finish(f"{name}_interior", bk, dm, parent=root)
    if sill:
        sm = bmesh.new()
        _prism(sm, (-w / 2 - 0.06, -0.05, -0.025), (w / 2 + 0.06, -0.05, -0.025), 0.09, 0.025, up=(0, 0, 1))
        _finish(f"{name}_sill", sm, pk.mat(f"{name}_sill", sill_color, "stone", wear=1.2), parent=root)
    return root


# ----------------------------------------------------------------------------- door
def door(name, size=(0.9, 2.1), loc=(0, 0, 0), rot=(0, 0, 0), kind="panel", shape="rect", color="#5a3b2a",
         color2="#efece4", depth=0.05, parent=None, frame=0.08):
    """A door: kind panel (painted with raised panels), plank (vertical boards with a Z brace), barn (boards, trim
    and X brace, sliding track above), glass (frame and glass), roller (metal shutter slats) or plank with shape arch
    (church door with iron straps). size (w, h); loc = bottom centre, facing -y; color = leaf, color2 = trim / frame.
    Inside wall(openings=[dict(..., fill="door", kind=...)]) it is placed for you."""
    w, h = float(size[0]), float(size[1])
    root = _root(name, loc, rot, parent)
    trim = pk.mat(f"{name}_trim", color2, "paint", wear=1.0)
    ol = _outline(w, h, shape)
    fb = bmesh.new()
    n = len(ol)
    for i in range(n):
        p, q = ol[i], ol[(i + 1) % n]
        if abs(p[1]) < 1e-6 and abs(q[1]) < 1e-6:
            continue    # no frame across the threshold
        _prism(fb, (p[0], -0.01, p[1]), (q[0], -0.01, q[1]), float(frame) / 2, 0.04, up=(0, 1, 0))
    _finish(f"{name}_frame", fb, trim, parent=root)
    lw = w - float(frame)
    bm = bmesh.new()
    y = depth / 2 + 0.01
    if kind in ("plank", "barn"):
        nb = max(3, round(lw / 0.14))
        bw = lw / nb
        for k in range(nb):
            xc = -lw / 2 + bw * (k + 0.5)
            top = _top_at(xc, w, h, shape) - float(frame) / 2
            _prism(bm, (xc, y, 0.01), (xc, y, top), bw / 2 - 0.003, depth / 2, up=(0, 1, 0))
        leaf = surface(f"{name}_boards", "wood", color, wear=1.3, streaks=0.3)
        _finish(f"{name}_leaf", bm, leaf, parent=root)
        br = bmesh.new()
        yb = -0.005
        if kind == "barn":
            hh = min(h, _top_at(0, w, h, shape)) - float(frame) / 2
            for a_, b_ in (((-lw / 2, 0.08), (lw / 2, 0.08)), ((-lw / 2, hh - 0.08), (lw / 2, hh - 0.08)),
                           ((-lw / 2 + 0.07, 0.0), (-lw / 2 + 0.07, hh)), ((lw / 2 - 0.07, 0.0), (lw / 2 - 0.07, hh)),
                           ((-lw / 2, h * 0.5), (lw / 2, h * 0.5)),
                           ((-lw / 2 + 0.1, 0.12), (lw / 2 - 0.1, h * 0.5 - 0.05)),
                           ((lw / 2 - 0.1, 0.12), (-lw / 2 + 0.1, h * 0.5 - 0.05)),
                           ((-lw / 2 + 0.1, h * 0.5 + 0.05), (lw / 2 - 0.1, hh - 0.12)),
                           ((lw / 2 - 0.1, h * 0.5 + 0.05), (-lw / 2 + 0.1, hh - 0.12))):
                _prism(br, (a_[0], yb, a_[1]), (b_[0], yb, b_[1]), 0.06, 0.02, up=(0, 1, 0))
            _finish(f"{name}_brace", br, trim, parent=root)
            tr = bmesh.new()
            _prism(tr, (-w * 1.05, -0.06, h + 0.12), (w * 1.05, -0.06, h + 0.12), 0.04, 0.03, up=(0, 0, 1))
            _finish(f"{name}_track", tr, pk.mat(f"{name}_track", "#2a2a2a", "metal", rough=0.6, wear=1.5), parent=root)
        else:
            iron = pk.mat(f"{name}_iron", "#1d1c1b", "metal", rough=0.7, wear=1.5)
            if shape == "arch":
                for zz in (0.25 * h, 0.55 * h):
                    _prism(br, (-lw / 2, yb, zz), (lw * 0.3, yb, zz), 0.03, 0.008, up=(0, 1, 0))
                _finish(f"{name}_straps", br, iron, parent=root)
            else:
                for a_, b_ in (((-lw / 2 + 0.04, 0.3), (lw / 2 - 0.04, 0.3)),
                               ((-lw / 2 + 0.04, h - 0.35), (lw / 2 - 0.04, h - 0.35)),
                               ((-lw / 2 + 0.1, 0.35), (lw / 2 - 0.1, h - 0.4))):
                    _prism(br, (a_[0], yb, a_[1]), (b_[0], yb, b_[1]), 0.06, 0.015, up=(0, 1, 0))
                _finish(f"{name}_brace", br, surface(f"{name}_brace_wood", "wood", color, wear=1.4), parent=root)
    elif kind == "roller":
        ns = max(4, round(h / 0.08))
        for k in range(ns):
            zz = h * (k + 0.5) / ns
            _prism(bm, (-lw / 2, y, zz), (lw / 2, y, zz), h / ns / 2 - 0.004, depth / 3, up=(0, 0, 1))
        _finish(f"{name}_leaf", bm, pk.mat(f"{name}_slats", color, "paint", wear=1.4), parent=root)
    else:                    # panel or glass: a leaf slab
        _slab(bm, [(x * lw / w, z) for x, z in ol], 0.0, depth)
        _finish(f"{name}_leaf", bm, pk.mat(f"{name}_paint", color, "paint", wear=1.0), parent=root)
        dec = bmesh.new()
        if kind == "glass":
            gw, gh = lw * 0.72, h * 0.62
            gm = bmesh.new()
            gm.faces.new([gm.verts.new((x, -0.003, z + h * 0.3)) for x, z in _outline(gw, gh, "rect")])
            _finish(f"{name}_glass", gm, _thin_glass(f"{name}_glass", dirt=0.4), parent=root)
        else:
            for (x0, x1, z0, z1) in ((-0.38, -0.04, 0.12, 0.45), (0.04, 0.38, 0.12, 0.45),
                                     (-0.38, -0.04, 0.52, 0.92), (0.04, 0.38, 0.52, 0.92)):
                X0, X1, Z0, Z1 = x0 * lw, x1 * lw, z0 * h, z1 * h
                for a_, b_ in (((X0, Z0), (X1, Z0)), ((X1, Z0), (X1, Z1)), ((X1, Z1), (X0, Z1)), ((X0, Z1), (X0, Z0))):
                    _prism(dec, (a_[0], -0.006, a_[1]), (b_[0], -0.006, b_[1]), 0.012, 0.006, up=(0, 1, 0))
            _finish(f"{name}_mould", dec, pk.mat(f"{name}_mould", color, "paint", wear=1.0), parent=root)
    if kind != "roller":
        hd = bmesh.new()
        _prism(hd, (lw / 2 - 0.07, -0.03, 1.0), (lw / 2 - 0.07, -0.03, 1.0 + 0.12), 0.012, 0.012)
        _finish(f"{name}_handle", hd, pk.mat(f"{name}_handle", "#2b2a28" if kind in ("plank", "barn") else "#b8a77a",
                                             "metal", rough=0.35), parent=root)
    return root


# ----------------------------------------------------------------------------- roof
def roof(name, size=(8.0, 6.0), loc=(0, 0, 0), rot=(0, 0, 0), kind="gable", pitch=35.0, covering="tiles",
         overhang=0.4, thickness=0.15, color=None, color2=None, scale=1.0, wear=1.0, streaks=0.3):
    """A roof over a size=(w, d) footprint; loc = footprint centre at eave height (the top of the walls), the ridge
    runs along local x. kind gable, gambrel (barn: steep lower and shallow upper slopes, pitch = upper), hip,
    pyramid (also spires: pitch 70-80), shed (rising towards +y), flat, cone (round towers and spires; w = diameter)
    or dome. covering = surface() roof pattern (tiles, slate, shingles, metal_roof, copper, thatch, corrugated, ...);
    overhang beyond the walls in metres. Returns the roof object."""
    w, d = float(size[0]), float(size[1])
    o_, th = float(overhang), float(thickness)
    tp = math.tan(math.radians(float(pitch)))
    mat = surface(f"{name}_{covering}", covering, color, color2, scale, wear, streaks)
    bm = bmesh.new()
    V = lambda x, y, z: bm.verts.new((x, y, z))  # noqa: E731
    W, D = w / 2 + o_, d / 2 + o_
    ridge = []
    if kind in ("cone", "dome"):
        r = w / 2 + o_
        if kind == "cone":
            prof = [(r, -o_ * tp), (0.0, w / 2 * tp)]
        else:
            prof = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in range(0, 91, 6)]
        segs = 48
        rings = []
        for rr, zz in prof:
            if rr < 1e-6:
                rings.append([V(0, 0, zz)])
            else:
                rings.append([V(rr * math.cos(2 * math.pi * i / segs), rr * math.sin(2 * math.pi * i / segs), zz)
                              for i in range(segs)])
        for A, B in zip(rings[:-1], rings[1:]):
            for i in range(segs):
                j = (i + 1) % segs
                if len(B) == 1:
                    bm.faces.new((A[i], A[j], B[0]))
                else:
                    bm.faces.new((A[i], A[j], B[j], B[i]))
        if kind == "dome" and len(rings[-1]) > 1:
            bm.faces.new(rings[-1])
    elif kind == "gable":
        zr = d / 2 * tp
        ze = -o_ * tp
        for s in (-1, 1):
            bm.faces.new((V(-W, s * D, ze), V(W, s * D, ze), V(W, 0, zr), V(-W, 0, zr)))
        ridge = [(-W, zr), (W, zr)]
    elif kind == "gambrel":
        r1, z1, z2 = _gambrel(d / 2, float(pitch))
        ze = -o_ * math.tan(math.radians(60))
        for s in (-1, 1):
            bm.faces.new((V(-W, s * D, ze), V(W, s * D, ze), V(W, s * (d / 2 - r1), z1), V(-W, s * (d / 2 - r1), z1)))
            bm.faces.new((V(-W, s * (d / 2 - r1), z1), V(W, s * (d / 2 - r1), z1), V(W, 0, z2), V(-W, 0, z2)))
        ridge = [(-W, z2), (W, z2)]
    elif kind in ("hip", "pyramid"):
        ze = -o_ * tp
        if kind == "pyramid" or abs(w - d) < 1e-3:
            zr = min(w, d) / 2 * tp
            ap = V(0, 0, zr)
            c = [V(-W, -D, ze), V(W, -D, ze), V(W, D, ze), V(-W, D, ze)]
            for i in range(4):
                bm.faces.new((c[i], c[(i + 1) % 4], ap))
        else:
            zr = min(w, d) / 2 * tp
            if w >= d:
                e = w / 2 - d / 2
                r0, r1_ = V(-e, 0, zr), V(e, 0, zr)
                c = [V(-W, -D, ze), V(W, -D, ze), V(W, D, ze), V(-W, D, ze)]
                bm.faces.new((c[0], c[1], r1_, r0))
                bm.faces.new((c[2], c[3], r0, r1_))
                bm.faces.new((c[1], c[2], r1_))
                bm.faces.new((c[3], c[0], r0))
                ridge = [(-e, zr), (e, zr)]
            else:
                e = d / 2 - w / 2
                r0, r1_ = V(0, -e, zr), V(0, e, zr)
                c = [V(-W, -D, ze), V(W, -D, ze), V(W, D, ze), V(-W, D, ze)]
                bm.faces.new((c[1], c[2], r1_, r0))
                bm.faces.new((c[3], c[0], r0, r1_))
                bm.faces.new((c[0], c[1], r0))
                bm.faces.new((c[2], c[3], r1_))
    elif kind == "shed":
        bm.faces.new((V(-W, -D, -o_ * tp), V(W, -D, -o_ * tp), V(W, D, (d + o_) * tp), V(-W, D, (d + o_) * tp)))
    else:   # flat
        bm.faces.new((V(-W, -D, 0.0), V(W, -D, 0.0), V(W, D, 0.0), V(-W, D, 0.0)))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)     # one continuous shell: no cracks at knees / hips
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.z < 0:
            f.normal_flip()
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(str(name), me)
    pk._link(o)
    # the slope passes over the walls' centre line at eave height; lift it so walls up to 0.3 m thick stay under it
    lower = 60.0 if kind == "gambrel" else float(pitch)
    lift = 0.0 if kind in ("flat", "dome") else 0.15 * math.tan(math.radians(min(lower, 80.0)))
    o.location = (loc[0], loc[1], loc[2] + lift)
    o.rotation_euler = pk._rot(rot)
    me.materials.append(mat)
    if kind in ("cone", "dome"):
        _cyl_uv(o, w / 2 + o_)
        me.shade_smooth()
    else:
        uv_metric(o)
    sol = o.modifiers.new("thickness", "SOLIDIFY")
    sol.thickness = th
    sol.offset = -1.0
    sol.use_even_offset = True
    if ridge:   # ridge cap
        rb = bmesh.new()
        _prism(rb, (ridge[0][0], 0, ridge[0][1] + 0.02), (ridge[1][0], 0, ridge[1][1] + 0.02), 0.12, 0.06)
        _finish(f"{name}_ridge", rb, mat, parent=o)
    return o


# ----------------------------------------------------------------------------- planks
_BOARD = {"deck": ("#8a7865", 0.75, 0.010), "dock": ("#6f6252", 0.85, 0.014), "floor": ("#9a6b43", 0.30, 0.002),
          "boardwalk": ("#7d6a55", 0.80, 0.012)}


def planks(name, size=(4.0, 2.0), loc=(0, 0, 0), rot=(0, 0, 0), kind="deck", board=0.14, gap=None, thickness=0.04,
           color=None, lengths=(1.8, 4.2), wear=1.0, seed=0):
    """Real boards laid side by side over size=(length along x, width along y), top at loc (decks, docks, piers,
    jetties, boardwalks, floors, bridge decks, benches, tabletops): kind deck, dock, boardwalk (weathered, gaps) or
    floor (tight, varnished); board = board width, boards are cut into random lengths with staggered joints; each
    board gets its own shade. Returns the object."""
    col0, rough, gap0 = _BOARD.get(kind, _BOARD["deck"])
    g = float(gap if gap is not None else gap0)
    L, Wd = float(size[0]), float(size[1])
    rng = random.Random(seed)
    bm = bmesh.new()
    lay = bm.faces.layers.float.new("board")
    nrow = max(1, round(Wd / (board + g)))
    bw = Wd / nrow
    for r in range(nrow):
        yc = -Wd / 2 + bw * (r + 0.5)
        x = -L / 2 - rng.uniform(0, lengths[1] * 0.5)
        while x < L / 2:
            seg = rng.uniform(*lengths)
            x0, x1 = max(x, -L / 2), min(x + seg, L / 2)
            if x1 - x0 > 0.05:
                n0 = len(bm.faces)
                dz = rng.uniform(-0.002, 0.002)
                _prism(bm, (x0 + g / 2, yc, -thickness / 2 + dz), (x1 - g / 2, yc, -thickness / 2 + dz),
                       bw / 2 - g / 2, thickness / 2)
                bm.faces.ensure_lookup_table()
                rv = rng.random()
                for fi in range(n0, len(bm.faces)):
                    bm.faces[fi][lay] = rv
            x += seg
    m = bpy.data.materials.new(f"{name}_boards")
    m["photokit"] = 1
    m.use_nodes = True
    T = pk._NT(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    base = pk.rgb(color or col0)
    at = T.node("ShaderNodeAttribute", attribute_name="board", attribute_type="GEOMETRY")
    uvn = T.node("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    vec = uvn.outputs["UV"]
    grain = T.noise(_stretch(T, vec, 1.2, 25.0), 4.0, 6, 0.6, distortion=1.0)
    col = T.mix(T.maprange(at.outputs["Fac"], 0, 1, 0, 0.55), base, _sc(base, 0.62))
    col = T.mix(T.maprange(grain, 0.35, 0.7, 0, 0.35 * max(0.3, float(wear))), col, _sc(base, 0.5))
    T.link(col, b.inputs["Base Color"])
    T.link(T.maprange(at.outputs["Fac"], 0, 1, max(0.05, rough - 0.1), min(1.0, rough + 0.1)), b.inputs["Roughness"])
    bp = T.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.6
    bp.inputs["Distance"].default_value = 0.002
    T.link(grain, bp.inputs["Height"])
    T.link(bp.outputs["Normal"], b.inputs["Normal"])
    return _finish(name, bm, m, loc, rot)


# ----------------------------------------------------------------------------- railing / fence
_RAIL = {"metal": "#2e3336", "wood": "#6b5a45", "picket": "#ecebe6", "guardrail": "#a9aeb1", "chainlink": "#9aa0a3",
         "wire": "#5b4a38", "chain": "#2a2a2a"}


def railing(name, points, height=1.0, kind="metal", spacing=None, color=None, wear=1.0):
    """A railing or fence along points [(x, y, z), ...] (its base line): kind metal (posts, rails and balusters:
    bridges, piers, balconies, catwalks), wood (post and rail: farms, paddocks), picket (garden fence), guardrail
    (road crash barrier), chainlink (mesh fence), wire (posts and strands) or chain (bollards and hanging chains);
    spacing = post spacing in metres. Returns one object."""
    pts = [Vector(p) if len(p) == 3 else Vector((p[0], p[1], 0.0)) for p in points]
    if len(pts) < 2:
        raise ValueError("railing(): needs at least two points")
    h = float(height)
    sp = float(spacing or {"metal": 1.5, "wood": 2.4, "picket": 2.0, "guardrail": 2.0, "chainlink": 2.5,
                           "wire": 3.0, "chain": 2.0}.get(kind, 2.0))
    bm = bmesh.new()
    mesh_bm = bmesh.new()
    posts = []
    for a, b in zip(pts[:-1], pts[1:]):
        seg = (b - a)
        n = max(1, round(seg.length / sp))
        for i in range(n + (1 if b is pts[-1] else 0)):
            posts.append((a + seg * (i / n), seg.normalized()))
    for p, t in posts:
        if kind == "chain":
            _prism(bm, p, p + UP * 0.8 * h, 0.07, 0.07, up=t)
        elif kind != "guardrail":
            s = {"metal": 0.025, "wood": 0.06, "picket": 0.045, "chainlink": 0.03, "wire": 0.05}.get(kind, 0.03)
            _prism(bm, p, p + UP * (h + (0.05 if kind in ("wood", "picket") else 0.0)), s, s, up=t)
        else:
            _prism(bm, p, p + UP * 0.75 * h, 0.05, 0.08, up=t)
    for a, b in zip(pts[:-1], pts[1:]):
        t = (b - a).normalized()
        L = (b - a).length
        if kind == "metal":
            for zz, s in ((h, 0.03), (0.45 * h, 0.015), (0.06, 0.015)):
                _prism(bm, a + UP * zz, b + UP * zz, s, s)
            nb = max(1, round(L / 0.12))
            for i in range(1, nb):
                q = a + (b - a) * (i / nb)
                _prism(bm, q + UP * 0.06, q + UP * h, 0.008, 0.008, up=t)
        elif kind == "wood":
            for zz in (0.3 * h, 0.62 * h, 0.95 * h):
                _prism(bm, a + UP * zz, b + UP * zz, 0.025, 0.06)
        elif kind == "picket":
            for zz in (0.25 * h, 0.8 * h):
                _prism(bm, a + UP * zz, b + UP * zz, 0.02, 0.035)
            nb = max(1, round(L / 0.13))
            for i in range(nb):
                q = a + (b - a) * ((i + 0.5) / nb) + t.cross(UP).normalized() * -0.03
                top = h * (1.0 + 0.02 * math.sin(i))
                _prism(bm, q + UP * 0.03, q + UP * top, 0.035, 0.011, up=t)
                tip = bm.verts.new(q + UP * (top + 0.06))
                bm.verts.ensure_lookup_table()
                nv = len(bm.verts)
                ring = [bm.verts[nv - 5 + k] for k in range(4)]
                for k in range(4):
                    bm.faces.new((ring[k], ring[(k + 1) % 4], tip))
        elif kind == "guardrail":
            side = t.cross(UP).normalized()
            prof = [(0.0, 0.0), (0.04, 0.07), (0.0, 0.155), (0.04, 0.24), (0.0, 0.31)]
            z0 = 0.75 * h - 0.31
            rows = [[bm.verts.new(a + UP * (z0 + zz) + side * (-0.09 - off)) for off, zz in prof],
                    [bm.verts.new(b + UP * (z0 + zz) + side * (-0.09 - off)) for off, zz in prof]]
            for k in range(len(prof) - 1):
                bm.faces.new((rows[0][k], rows[1][k], rows[1][k + 1], rows[0][k + 1]))
        elif kind == "chainlink":
            _prism(bm, a + UP * h, b + UP * h, 0.02, 0.02)
            side = t.cross(UP).normalized() * 0.005
            mesh_bm.faces.new((mesh_bm.verts.new(a + side + UP * 0.04), mesh_bm.verts.new(b + side + UP * 0.04),
                               mesh_bm.verts.new(b + side + UP * h), mesh_bm.verts.new(a + side + UP * h)))
        elif kind == "wire":
            for zz in (0.3 * h, 0.55 * h, 0.8 * h, h):
                _prism(bm, a + UP * zz, b + UP * zz, 0.002, 0.002)
        elif kind == "chain":
            n = 16
            for i in range(n):
                u0, u1 = i / n, (i + 1) / n
                z0 = 0.7 * h - 4 * 0.12 * L * u0 * (1 - u0) * 0.5
                z1 = 0.7 * h - 4 * 0.12 * L * u1 * (1 - u1) * 0.5
                _prism(bm, a + (b - a) * u0 + UP * z0, a + (b - a) * u1 + UP * z1, 0.012, 0.012)
    kindmat = {"metal": "paint", "picket": "paint", "guardrail": "metal", "chainlink": "metal", "chain": "metal"}
    if kind in ("wood", "wire"):
        mt = surface(f"{name}_wood", "wood", color or _RAIL[kind], wear=1.5, streaks=0.3)
    else:
        mt = pk.mat(f"{name}_{kind}", color or _RAIL[kind], kindmat.get(kind, "paint"),
                    rough=0.4 if kind in ("guardrail", "chainlink") else None, wear=float(wear))
    o = _finish(name, bm, mt)
    if kind == "chainlink" and len(mesh_bm.faces):
        cm = bpy.data.materials.new(f"{name}_mesh")
        cm["photokit"] = 1
        cm.use_nodes = True
        nt = cm.node_tree
        T = pk._NT(nt)
        out = nt.nodes["Material Output"]
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = pk.rgb(color or _RAIL["chainlink"])
        b.inputs["Metallic"].default_value = 0.8
        b.inputs["Roughness"].default_value = 0.4
        uvn = T.node("ShaderNodeUVMap")
        uvn.uv_map = "UVMap"
        sep = T.node("ShaderNodeSeparateXYZ")
        T.link(uvn.outputs["UV"], sep.inputs[0])
        d1 = _frac(T, T.math("ADD", sep.outputs["X"], sep.outputs["Y"]), 0.06)
        d2 = _frac(T, T.math("SUBTRACT", sep.outputs["X"], sep.outputs["Y"]), 0.06)
        wire1 = T.maprange(T.math("ABSOLUTE", T.math("SUBTRACT", d1, 0.5)), 0.42, 0.47, 0, 1)
        wire2 = T.maprange(T.math("ABSOLUTE", T.math("SUBTRACT", d2, 0.5)), 0.42, 0.47, 0, 1)
        mask = T.math("MAXIMUM", wire1, wire2)
        tr = T.node("ShaderNodeBsdfTransparent")
        mx = T.node("ShaderNodeMixShader")
        T.link(mask, mx.inputs["Fac"])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(b.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
        _finish(f"{name}_mesh", mesh_bm, cm, parent=None)
    else:
        mesh_bm.free()
    return o


# ============================================================================= batch 2: machines and vehicles
def _revolve_y(bm, profile, segs, uv_layer=None, r_ref=None):
    """Surface of revolution about the local y axis from a profile [(r, y), ...]; returns the rings of vertices."""
    rings = []
    for r, y in profile:
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segs), y, r * math.sin(2 * math.pi * i / segs)))
                      for i in range(segs)])
    acc = [0.0]
    for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:]):
        acc.append(acc[-1] + math.hypot(r1 - r0, y1 - y0))
    R = r_ref or max(r for r, _ in profile)
    for k, (A, B) in enumerate(zip(rings[:-1], rings[1:])):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((A[i], A[j], B[j], B[i]))
            if uv_layer is not None:
                for lp, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                    lp[uv_layer].uv = (2 * math.pi * R * ii / segs, acc[kk])
    return rings


def panel(name, size=(2.0, 1.0), loc=(0, 0, 0), rot=(0, 0, 0), kind="flat", depth=0.04, color="#7d8489",
          wear=1.0, streaks=0.3, pitch=0.3, metal=False):
    """A sheet-metal or painted panel in its local XZ plane, facing -y (rot turns it): vehicle and container sides,
    machinery casings, doors of cabinets, hoardings. kind flat, ribbed (raised vertical ribs every `pitch` m: truck
    bodies, shipping containers), corrugated, riveted (rivet rows along the edges), louvred (vent slats) or grille
    (bars). size (w, h); loc = bottom centre. Returns the object."""
    w, h = float(size[0]), float(size[1])
    bm = bmesh.new()
    _slab(bm, [(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)], 0.0, depth)
    if kind == "ribbed":
        n = max(1, round(w / float(pitch)))
        for k in range(n + 1):
            x = -w / 2 + w * k / n
            _prism(bm, (x, -0.012, 0.02), (x, -0.012, h - 0.02), 0.03, 0.014, up=(0, 1, 0))
    elif kind == "riveted":
        step = 0.06
        for (x0, z0, x1, z1) in ((-w / 2 + 0.04, 0.04, w / 2 - 0.04, 0.04), (-w / 2 + 0.04, h - 0.04, w / 2 - 0.04, h - 0.04),
                                 (-w / 2 + 0.04, 0.04, -w / 2 + 0.04, h - 0.04), (w / 2 - 0.04, 0.04, w / 2 - 0.04, h - 0.04)):
            n = max(1, round(math.hypot(x1 - x0, z1 - z0) / step))
            for k in range(n + 1):
                x, z = x0 + (x1 - x0) * k / n, z0 + (z1 - z0) * k / n
                _prism(bm, (x, 0.0, z), (x, -0.008, z), 0.006, 0.006, up=(0, 0, 1))
    elif kind == "louvred":
        n = max(2, round(h / 0.06))
        for k in range(n):
            z = h * (k + 0.5) / n
            _prism(bm, (-w / 2 + 0.03, -0.015, z), (w / 2 - 0.03, -0.015, z), h / n * 0.55, 0.004, up=(0, 0.6, 0.8))
    elif kind == "grille":
        n = max(2, round(w / 0.05))
        for k in range(1, n):
            x = -w / 2 + w * k / n
            _prism(bm, (x, -0.01, 0.02), (x, -0.01, h - 0.02), 0.006, 0.01, up=(0, 1, 0))
        for z in (h * 0.33, h * 0.66):
            _prism(bm, (-w / 2, -0.012, z), (w / 2, -0.012, z), 0.008, 0.008, up=(0, 0, 1))
    if kind == "corrugated":
        m = surface(f"{name}_sheet", "corrugated", color, wear=wear, streaks=streaks)
    else:
        m = pk.mat(f"{name}_paint", color, "metal" if metal else "paint", wear=float(wear))
    return _finish(name, bm, m, loc, rot)


def wheel(name, radius=0.5, width=0.3, loc=(0, 0, 0), rot=(0, 0, 0), kind="truck", rim_color="#8d9093",
          tyre_color="#1d1d1d", tread="road", wear=1.0):
    """A wheel with a real tyre (rounded profile, tread blocks, sidewall) and a rim, axle along local y (rot turns
    it): kind truck (deep steel rim with hand holes and wheel nuts), car (alloy spokes), aircraft (hub disc), steel
    (plain pressed rim) or spoked (cart / bicycle style). radius = outer tyre radius in metres; tread road or offroad.
    loc = wheel centre. Returns the root (tyre, rim and nuts are its children)."""
    R, Wd = float(radius), float(width)
    root = _root(name, loc, rot)
    rr = R * (0.58 if kind != "aircraft" else 0.5)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    prof = []
    for k in range(13):
        a = math.pi * k / 12
        prof.append((rr + (R - rr) * (0.5 + 0.5 * math.sin(a)) ** 0.35 * 1.0 if 0 < k < 12 else rr,
                     -Wd / 2 * math.cos(a)))
    _revolve_y(bm, prof, 64, uvl, R)
    m = bpy.data.materials.new(f"{name}_tyre")
    m["photokit"] = 1
    m.use_nodes = True
    T = pk._NT(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    base = pk.rgb(tyre_color, lo=0.01)
    uvn = T.node("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(uvn.outputs["UV"], sep.inputs[0])
    span = sum(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in zip(prof[:-1], prof[1:]))
    band = T.math("MULTIPLY", T.maprange(sep.outputs["Y"], span * 0.3, span * 0.36, 0, 1),
                  T.maprange(sep.outputs["Y"], span * 0.64, span * 0.7, 1, 0))
    blk = 0.05 if tread == "road" else 0.09
    col, fac = _brick(T, uvn.outputs["UV"], blk, span * 0.13, 0.012 if tread == "road" else 0.03, base, base, (0.0, 0.0, 0.0, 1))
    T.link(T.mix(T.maprange(T.noise(uvn.outputs["UV"], 8.0, 6, 0.6), 0.4, 0.7, 0, 0.3 * wear), base,
                 _sc(base, 2.2)), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    bp = T.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 1.0
    bp.inputs["Distance"].default_value = 0.01 if tread == "road" else 0.02
    T.link(T.math("MULTIPLY", T.math("SUBTRACT", 1.0, fac), band), bp.inputs["Height"])
    T.link(bp.outputs["Normal"], b.inputs["Normal"])
    _finish(f"{name}_tyre", bm, m, parent=root, uv=False)
    rim = pk.mat(f"{name}_rim", rim_color, "metal" if kind in ("car", "aircraft") else "paint",
                 rough=0.35 if kind == "car" else None, wear=float(wear))
    rb = bmesh.new()
    dish = Wd * (0.35 if kind == "truck" else 0.25)
    rprof = [(rr * 1.02, -Wd * 0.42), (rr * 0.97, -Wd * 0.36), (rr * 0.9, -dish * 0.4), (rr * 0.45, -dish * 0.15),
             (rr * 0.22, -dish * 0.25), (rr * 0.12, -dish * 0.45), (0.001, -dish * 0.45)]
    if kind == "spoked":
        rprof = [(rr * 1.02, -Wd * 0.3), (rr * 0.92, -Wd * 0.3), (rr * 0.92, -Wd * 0.2)]
    _revolve_y(rb, rprof, 48)
    _finish(f"{name}_rim", rb, rim, parent=root)
    det = bmesh.new()
    if kind == "truck":
        for i in range(8):
            a = 2 * math.pi * i / 8
            x, z = rr * 0.17 * math.cos(a), rr * 0.17 * math.sin(a)
            _prism(det, (x, -dish * 0.45, z), (x, -dish * 0.45 - 0.03, z), 0.012, 0.012)
    elif kind in ("car", "spoked"):
        n = 5 if kind == "car" else 24
        for i in range(n):
            a = 2 * math.pi * i / n
            _prism(det, (rr * 0.15 * math.cos(a), -dish * 0.3, rr * 0.15 * math.sin(a)),
                   (rr * 0.9 * math.cos(a), -Wd * 0.3, rr * 0.9 * math.sin(a)),
                   0.025 * R if kind == "car" else 0.004, 0.012 * R if kind == "car" else 0.004, up=(0, 1, 0))
    if len(det.verts):
        _finish(f"{name}_detail", det, rim, parent=root)
    else:
        det.free()
    return root


def _catmull(p0, p1, p2, p3, t):
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def loft(name, stations, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, segments=40, smooth=6, caps=True):
    """A smooth shell lofted through cross-sections along local x: aircraft fuselages, ship and boat hulls, tanks,
    rockets, bus and train noses, buoys, bottles lying down. stations = [(x, width, height), ...] or
    (x, width, height, z_centre, squareness, keel): squareness 2 = ellipse ... 6+ = rounded box; keel 0-1 makes the
    lower half a V (boat hulls). Sections between stations are interpolated smoothly (smooth = slices per interval).
    UVs in metres (u along x, v around the section) for surface() / liveries. Returns the object."""
    st = []
    for s_ in stations:
        s_ = tuple(float(v) for v in s_)
        x, w, h = s_[:3]
        st.append((x, w, h, s_[3] if len(s_) > 3 else 0.0, s_[4] if len(s_) > 4 else 2.0, s_[5] if len(s_) > 5 else 0.0))
    st.sort()
    P = [Vector(s_) for s_ in st]
    sl = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(0, i - 1)], P[i], P[i + 1], P[min(len(P) - 1, i + 2)]
        for k in range(int(smooth)):
            sl.append(_catmull(p0, p1, p2, p3, k / smooth))
    sl.append(P[-1])
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rings, vcoord = [], []
    for s_ in sl:
        x, w, h, zc, sq, keel = s_
        w, h, sq = max(w, 1e-4), max(h, 1e-4), max(sq, 1.0)
        ring, acc, prev = [], [0.0], None
        for i in range(segments):
            a = 2 * math.pi * i / segments
            c, s = math.cos(a), math.sin(a)
            y = w / 2 * math.copysign(abs(c) ** (2 / sq), c)
            z = h / 2 * math.copysign(abs(s) ** (2 / sq), s)
            if s < 0 and keel > 0:
                z *= 1 - keel * min(1.0, abs(y) / (w / 2))
            p = Vector((x, y, zc + z))
            if prev is not None:
                acc.append(acc[-1] + (p - prev).length)
            prev = p
            ring.append(bm.verts.new(p))
        rings.append(ring)
        vcoord.append(acc)
    for k in range(len(rings) - 1):
        A, B = rings[k], rings[k + 1]
        for i in range(segments):
            j = (i + 1) % segments
            f = bm.faces.new((A[i], A[j], B[j], B[i]))
            for lp, (ii, kk) in zip(f.loops, ((i, k), (j, k), (j, k + 1), (i, k + 1))):
                lp[uvl].uv = (sl[kk][0], vcoord[kk][ii] if ii or j != 0 else vcoord[kk][-1])
    if caps:
        for ring in (rings[0], rings[-1]):
            bm.faces.new(ring)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    o = bpy.data.objects.new(str(name), me)
    pk._link(o)
    o.location, o.rotation_euler = tuple(loc), pk._rot(rot)
    me.materials.append(mat or pk.mat(f"{name}_paint", "#e8e8e6", "car_paint", wear=0.8))
    return o


def fin(name, root=(0, 0, 0), span=5.0, chord_root=3.0, chord_tip=1.2, sweep=25.0, thickness=0.12, dihedral=0.0,
        axis="y", mirror=False, mat=None):
    """A tapered aerofoil from its root: aircraft wings and tailplanes (axis y, mirror=True for both sides), fins and
    rudders (axis z), propeller and turbine blades, keels and rudders of boats. root = leading edge at the root
    (aircraft nose towards +x), span along the axis, chords in metres, sweep of the leading edge in degrees,
    thickness = thickness / chord, dihedral in degrees (wings rising towards the tips). Returns the object."""
    r0 = Vector(root)
    tsw, tdi = math.tan(math.radians(float(sweep))), math.tan(math.radians(float(dihedral)))

    def section(c, off, t):
        pts = []
        n = 12
        for k in range(n + 1):
            xx = (1 - math.cos(math.pi * k / n)) / 2
            yt = 5 * t * (0.2969 * math.sqrt(xx) - 0.126 * xx - 0.3516 * xx ** 2 + 0.2843 * xx ** 3 - 0.1036 * xx ** 4)
            pts.append((xx, yt))
        top = [(off - xx * c, yt * c) for xx, yt in pts]
        bot = [(off - xx * c, -yt * c) for xx, yt in reversed(pts[1:-1])]
        return top + bot

    bm = bmesh.new()
    sides = (1, -1) if mirror and axis == "y" else (1,)
    for sgn in sides:
        rings = []
        for frac, c in ((0.0, float(chord_root)), (1.0, float(chord_tip))):
            sp = float(span) * frac * sgn
            lead = r0.x - abs(sp) * tsw
            ring = []
            for xx, th in section(c, lead, float(thickness)):
                if axis == "y":
                    ring.append(bm.verts.new((xx, sgn * (abs(r0.y) + abs(sp)), r0.z + abs(sp) * tdi + th)))
                else:
                    ring.append(bm.verts.new((xx, r0.y + th, r0.z + abs(sp))))
            rings.append(ring)
        A, B = rings
        n = len(A)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((A[i], A[j], B[j], B[i]))
        bm.faces.new(A)
        bm.faces.new(B)
    return _finish(name, bm, mat or pk.mat(f"{name}_paint", "#e9e9e7", "car_paint", wear=0.8))


def ladder(name, p0, p1, width=0.45, rung=0.3, cage=False, facing=(0, -1), color="#3a3c3d", wear=1.2):
    """A fixed ladder from p0 (bottom) to p1 (top) (water towers, tanks, silos, ships, trucks, walls, pools); the
    climber faces `facing` (x, y); cage=True adds the safety hoops of tall industrial ladders. Returns the object."""
    a, b = Vector(p0), Vector(p1)
    f = Vector((facing[0], facing[1], 0)).normalized()
    side = f.cross(UP).normalized() * (float(width) / 2)
    bm = bmesh.new()
    for sgn in (-1, 1):
        _prism(bm, a + side * sgn, b + side * sgn, 0.025, 0.012, up=f)
    L = (b - a).length
    n = max(1, int(L / float(rung)))
    for k in range(1, n + 1):
        q = a + (b - a) * (k / (n + 0.5))
        _prism(bm, q - side, q + side, 0.012, 0.012)
    if cage and L > 3:
        z = 2.3
        while z < L:
            q = a + (b - a) * (z / L)
            ring = [q + side * math.cos(t_) * 1.6 - f * (0.35 + 0.35 * math.sin(t_)) for t_ in
                    [math.pi * i / 10 for i in range(11)]]
            for u, v in zip(ring[:-1], ring[1:]):
                _prism(bm, u, v, 0.012, 0.006, up=UP)
            z += 0.9
        for t_ in (0.3, 0.8, 1.5, 2.3, 2.8):
            off = side * math.cos(t_) * 1.6 - f * (0.35 + 0.35 * math.sin(t_))
            _prism(bm, a + (b - a) * (2.3 / L) + off, b + off, 0.012, 0.006, up=f)
    return _finish(name, bm, pk.mat(f"{name}_steel", color, "paint", wear=float(wear)))


def lamp(name, loc=(0, 0, 0), kind="street", height=6.0, heading=0.0, color="#2b2d2e", on=False, power=None,
         kelvin_k=3000):
    """A light fitting: kind street (pole, arm and head), wall (bracket and lantern; loc on the wall face), flood
    (floodlight housing), beacon (red aviation warning light on towers, masts, bridges), pendant (hanging shade).
    on=True lights it (night, dusk, interiors) with a real light of `power` W. heading turns it. Returns the root."""
    root = _root(name, loc, (0, 0, float(heading)))
    body = pk.mat(f"{name}_body", color, "paint", wear=1.2)
    glow = pk.mat(f"{name}_lens", "#fff2d6" if kind != "beacon" else "#ff2a1a", "emission" if on else "glass",
                  emission=12.0 if on else 0.0)
    bm = bmesh.new()
    lens = bmesh.new()
    H = float(height)
    if kind == "street":
        _prism(bm, (0, 0, 0), (0, 0, H), 0.06, 0.06, up=(1, 0, 0))
        _prism(bm, (0, 0, H - 0.1), (1.2, 0, H), 0.03, 0.03)
        _prism(bm, (1.1, 0, H - 0.02), (1.55, 0, H - 0.02), 0.14, 0.05)
        lens.faces.new([lens.verts.new(v) for v in ((1.15, -0.1, H - 0.08), (1.5, -0.1, H - 0.08), (1.5, 0.1, H - 0.08),
                                                     (1.15, 0.1, H - 0.08))])
        lp, aim = (1.33, 0, H - 0.15), (1.33, 0, 0)
    elif kind == "wall":
        _prism(bm, (0, 0, 0), (0, -0.3, 0), 0.02, 0.02)
        _prism(bm, (0, -0.35, -0.15), (0, -0.35, 0.15), 0.09, 0.09, up=(1, 0, 0))
        lens.faces.new([lens.verts.new(v) for v in ((-0.07, -0.44, -0.1), (0.07, -0.44, -0.1), (0.07, -0.44, 0.1),
                                                     (-0.07, -0.44, 0.1))])
        lp, aim = (0, -0.5, 0), None
    elif kind == "flood":
        _prism(bm, (0, 0, 0), (0, -0.15, 0), 0.03, 0.03)
        _prism(bm, (0, -0.15, 0), (0, -0.3, -0.06), 0.22, 0.16, up=(0, 0, 1))
        lens.faces.new([lens.verts.new(v) for v in ((-0.2, -0.31, -0.2), (0.2, -0.31, -0.2), (0.2, -0.31, 0.1),
                                                     (-0.2, -0.31, 0.1))])
        lp, aim = (0, -0.5, -0.1), (0, -6, -4)
    elif kind == "pendant":
        _prism(bm, (0, 0, 0), (0, 0, -1.0), 0.004, 0.004, up=(1, 0, 0))
        pk.lathe(f"{name}_shade", [(0.04, 0.0), (0.06, -0.05), (0.22, -0.25), (0.23, -0.27)], (0, 0, -1.0),
                 mat=body).parent = root
        lp, aim = (0, 0, -1.3), None
    else:   # beacon
        _prism(bm, (0, 0, 0), (0, 0, 0.12), 0.06, 0.06, up=(1, 0, 0))
        pk.sphere(f"{name}_dome", 0.07, (0, 0, 0.16), scale=(1, 1, 0.8), mat=glow).parent = root
        lp, aim = (0, 0, 0.3), None
    _finish(f"{name}_body", bm, body, parent=root)
    if len(lens.faces):
        _finish(f"{name}_lens", lens, glow, parent=root, uv=False)
    else:
        lens.free()
    if on:
        pw = float(power or {"street": 400, "wall": 60, "flood": 1500, "pendant": 80, "beacon": 20}.get(kind, 100))
        if aim is not None:
            sl = pk.spot_light(f"{name}_light", lp, aim, power=pw, angle=110 if kind == "street" else 60,
                               kelvin_k=kelvin_k)
        else:
            sl = pk.point_light(f"{name}_light", lp, power=pw, radius=0.05, kelvin_k=kelvin_k,
                                color="#ff3a2a" if kind == "beacon" else None)
        sl.parent = root
    return root


def sign(name, text="", size=(1.2, 0.6), loc=(0, 0, 0), rot=(0, 0, 0), kind="board", color="#1f4e8c",
         text_color="#f4f2ea", post=False, post_height=2.0, font="sans_bold", border=True, wear=1.0):
    """A sign: kind board (rigid panel, optional frame border and posts), plate (thin metal plate: street names,
    numbers, company plates), banner (cloth) or painted (lettering painted straight onto the surface behind, no
    board). size (w, h); loc = bottom centre of the board (or of the posts when post=True), facing -y; text is
    sized to fit. Returns the root."""
    w, h = float(size[0]), float(size[1])
    root = _root(name, loc, rot)
    z0 = float(post_height) if post else 0.0
    if kind != "painted":
        thick = {"board": 0.03, "plate": 0.004, "banner": 0.002}.get(kind, 0.02)
        bm = bmesh.new()
        _slab(bm, [(-w / 2, z0), (w / 2, z0), (w / 2, z0 + h), (-w / 2, z0 + h)], 0.0, thick)
        mk = "fabric" if kind == "banner" else ("metal" if kind == "plate" else "paint")
        _finish(f"{name}_board", bm, pk.mat(f"{name}_board", color, mk if mk != "metal" else "paint", wear=float(wear)),
                parent=root)
        if border and kind == "board":
            fb = bmesh.new()
            for a_, b_ in (((-w / 2, z0), (w / 2, z0)), ((w / 2, z0), (w / 2, z0 + h)), ((w / 2, z0 + h), (-w / 2, z0 + h)),
                           ((-w / 2, z0 + h), (-w / 2, z0))):
                _prism(fb, (a_[0], -0.005, a_[1]), (b_[0], -0.005, b_[1]), 0.015, 0.008, up=(0, 1, 0))
            _finish(f"{name}_border", fb, pk.mat(f"{name}_border", text_color, "paint", wear=float(wear)), parent=root)
        if post:
            pb = bmesh.new()
            for x in ((-w / 2 + 0.1, w / 2 - 0.1) if w > 0.8 else (0.0,)):
                _prism(pb, (x, 0.04, 0.0), (x, 0.04, z0 + h * 0.9), 0.035, 0.035, up=(1, 0, 0))
            _finish(f"{name}_posts", pb, pk.mat(f"{name}_post", "#6d7174", "metal", rough=0.5, wear=float(wear)),
                    parent=root)
    if text:
        lines = str(text).split("\n")
        size_t = min(h * 0.6 / max(1, len(lines)), w * 1.6 / max(len(s) for s in lines))
        tx = pk.text(f"{name}_text", text, size_t, (0, -0.012, z0 + h / 2), rot=(90, 0, 0),
                     mat=pk.mat(f"{name}_ink", text_color, "paint", wear=float(wear)), font=font)
        tx.parent = root
    return root


# ============================================================================= batch 3: nature and weather
def rock(name, size=1.0, loc=(0, 0, 0), rot=(0, 0, 0), kind="boulder", color="#7b756b", color2="#5d6a43", moss=0.0,
         seed=0, mat=None):
    """A natural rock with an irregular shape: kind boulder, slab (flat), pebble (smooth, rounded) or outcrop
    (jagged, partly buried); size = largest dimension in metres, or (length, width, height); moss 0-1 grows on its upper faces (color2).
    Every seed gives a different rock. Returns the object."""
    from mathutils import noise
    rng = random.Random(seed)
    sx, sy, sz = {"boulder": (1.0, 0.8, 0.65), "slab": (1.0, 0.75, 0.25), "pebble": (1.0, 0.75, 0.5),
                  "outcrop": (1.0, 0.7, 0.8)}.get(kind, (1, 0.8, 0.65))
    if isinstance(size, (tuple, list)):          # explicit (length, width, height)
        dims = [float(v) for v in (list(size) + [size[-1]] * 3)[:3]]
        sx, sy, sz = dims[0], dims[1], dims[2]
        size = 1.0
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4 if kind != "pebble" else 3, radius=0.5)
    off = Vector((rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-50, 50)))
    amp = {"boulder": 0.22, "slab": 0.15, "pebble": 0.06, "outcrop": 0.35}.get(kind, 0.2)
    for v in bm.verts:
        n = v.co.normalized()
        d = noise.fractal(n * 1.4 + off, 0.6, 2.2, 4)
        if kind in ("outcrop", "boulder"):
            d += 0.5 * abs(noise.noise(n * 3.0 + off * 0.5))
        v.co = n * (0.5 + amp * d)
        v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz)) * float(size)
        if kind == "outcrop" and v.co.z < 0:
            v.co.z *= 0.3
        if kind in ("boulder", "slab") and v.co.z < -0.2 * sz * size:
            v.co.z = -0.2 * sz * size + (v.co.z + 0.2 * sz * size) * 0.25
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    if kind != "pebble":
        me.set_sharp_from_angle(angle=math.radians(40))
    o = bpy.data.objects.new(str(name), me)
    pk._link(o)
    o.location, o.rotation_euler = tuple(loc), pk._rot(rot)
    if mat is None:
        mat = pk.mat(f"{name}_rock", color, "rock" if kind != "pebble" else "stone", wear=1.2)
        if moss > 0:
            _add_cover(mat, color2, float(moss), "moss")
    me.materials.append(mat)
    return o


def _add_cover(m, color, amount, kind="snow"):
    """Mix a covering (snow, moss, dust) into a material on the faces that look up."""
    if m is None or not m.use_nodes or m.get(f"cover_{kind}"):
        return
    nt = m.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if out is None or not out.inputs["Surface"].links:
        return
    src = out.inputs["Surface"].links[0].from_socket
    T = pk._NT(nt)
    geo = T.node("ShaderNodeNewGeometry")
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(geo.outputs["Normal"], sep.inputs[0])
    nz = sep.outputs["Z"]
    pos = geo.outputs["Position"]
    lo = 0.75 - 0.45 * min(1.0, amount)
    fac = T.math("MULTIPLY", T.maprange(nz, lo, lo + 0.2, 0, 1),
                 T.maprange(T.noise(pos, 3.0 if kind == "snow" else 6.0, 5, 0.6), 0.3, 0.6, 0.2, 1.0))
    cov = T.node("ShaderNodeBsdfPrincipled")
    cov.inputs["Base Color"].default_value = pk.rgb(color, hi=0.95)
    cov.inputs["Roughness"].default_value = 0.55 if kind == "snow" else 0.9
    if kind == "snow":
        cov.inputs["Subsurface Weight"].default_value = 0.5
        cov.inputs["Subsurface Scale"].default_value = 0.03
    mx = T.node("ShaderNodeMixShader")
    T.link(T.math("MINIMUM", T.math("MULTIPLY", fac, 1.4), 1.0), mx.inputs["Fac"])
    nt.links.new(src, mx.inputs[1])
    nt.links.new(cov.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    m[f"cover_{kind}"] = 1


def snow_cover(objects=None, amount=0.6, color="#f1f4f7"):
    """Fresh snow lying on every upward-facing surface (roofs, ledges, rocks, branches, ground, vehicles) of the
    given objects (default: everything in the scene so far): amount 0-1 = from a dusting to thick cover. Call it
    after building the scene, then add ground('snow') for snowy ground."""
    objs = objects if objects is not None else [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE")]
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    seen = set()
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if m is not None and m.name not in seen:
                seen.add(m.name)
                _add_cover(m, color, float(amount), "snow")
    return len(seen)


def reeds(area=(-3, 3, 0, 2), height=1.4, density=300, color="#6f7a3c", color2="#a39058", z=0.0, seed=0, name="reeds"):
    """Tall reeds, rushes and tall grass in clumps over area=(x0, x1, y0, y1) at height z (lake and river banks,
    marshes, ditches, field edges): height in metres, density = stems per m2 (capped). Returns the object."""
    x0, x1, y0, y1 = area
    o = pk.plane(name, (abs(x1 - x0), abs(y1 - y0)), ((x0 + x1) / 2, (y0 + y1) / 2, z), subdiv=16)
    total = min(float(density) * abs(x1 - x0) * abs(y1 - y0), 60000.0)
    ps = pk.hair(o, length=float(height), count=int(max(50, total / 6)), color=color, color2=color2, children=6,
                 show_emitter=False, seed=seed, kind="grass", spread=0.12, curl=0.05, gravity=0.15, tip=0.0,
                 root=0.004, clump=0.5)
    return o

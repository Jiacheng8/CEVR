"""photokit: fast scene helpers for the paint-over harness, preloaded into every model scene script.

Runs INSIDE Blender inside the bwrap sandbox (mounted read-only at /opt/photokit.py); blender_runner.py puts
every name of __all__ into the script's globals. Everything is built with bmesh and the data API: on this
shared host one bpy.ops call costs about a second, these helpers take milliseconds.

Defaults aim at a photograph rather than a clean CG render: every material from mat() has colour, roughness
and micro-bump variation (and crevice dirt), hard edges are bevelled, sky() is a physical Nishita sky, camera()
is a real lens with depth of field. Colours are sRGB like a colour picker ("#7a5c3e" or (r, g, b) in 0-1)
and are converted to linear albedo, clamped to physically plausible values.
Only procedural content: no images, HDRIs, add-ons or external assets (system fonts for text() only).
"""
from __future__ import annotations

import math
import os
import random

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils import Euler, Quaternion, Vector

__all__ = ["box", "sphere", "cylinder", "cone", "plane", "torus", "tube", "lathe", "extrude", "blob", "text",
           "mesh_object", "copy", "scatter", "hair", "lawn", "tree", "mat", "sky", "world", "camera", "area_light",
           "point_light", "spot_light", "flash", "stand_in", "subject_card", "ground", "capture", "height_at", "rgb", "kelvin", "Vector", "math",
           "random", "np",
           "bpy", "bmesh", "mathutils"]

FONTS = {"sans": "dejavu/DejaVuSans.ttf", "sans_bold": "dejavu/DejaVuSans-Bold.ttf",
         "serif": "dejavu/DejaVuSerif.ttf", "serif_bold": "dejavu/DejaVuSerif-Bold.ttf",
         "mono": "dejavu/DejaVuSansMono.ttf", "condensed": "dejavu/DejaVuSansCondensed-Bold.ttf",
         "narrow": "liberation/LiberationSansNarrow-Bold.ttf"}
FONT_ROOT = "/usr/share/fonts/truetype"
AO_DIRT = True          # crevice dirt through the Ambient Occlusion shader node


# ----------------------------------------------------------------------------- colour
def _lin1(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb(c, lo=0.004, hi=0.9):
    """sRGB colour ("#rrggbb", (r, g, b) or (r, g, b, a) in 0-1, or 0-255 ints) -> linear (r, g, b, 1),
    clamped to plausible albedo [lo, hi] (pass lo=0, hi=None for unclamped, e.g. light colours)."""
    if isinstance(c, str):
        s = c.lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        c = tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))
    c = tuple(float(v) for v in c[:3])
    if max(c) > 1.0:
        c = tuple(v / 255 for v in c)
    out = [_lin1(min(max(v, 0.0), 1.0)) for v in c]
    if hi is not None:
        out = [min(max(v, lo), hi) for v in out]
    return (*out, 1.0)


def kelvin(k):
    """Colour temperature (1000-12000 K) -> linear RGB of a light (approximation of a black body)."""
    t = max(1000.0, min(40000.0, float(k))) / 100
    r = 255 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60) ** -0.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.52 * math.log(t - 10) - 305.04)
    return rgb((min(max(r, 0), 255), min(max(g, 0), 255), min(max(b, 0), 255)), lo=0, hi=None)


# ----------------------------------------------------------------------------- objects
def _rot(rot):
    return Euler(tuple(math.radians(float(a)) for a in rot), "XYZ")


def _link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _obj(name, data, loc, rot, scale, mat):
    o = bpy.data.objects.new(str(name), data)
    o.location = tuple(loc)
    o.rotation_euler = _rot(rot)
    o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else tuple(scale)
    if mat is not None:
        data.materials.append(mat)
    return _link(o)


def _mesh(name, bm, smooth=True, sharp_deg=None):
    me = bpy.data.meshes.new(str(name))
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
        if sharp_deg is not None:
            me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    return me


def _bevel(o, width, segments=3):
    if width and width > 0:
        m = o.modifiers.new("bevel", "BEVEL")
        m.width = float(width)
        m.segments = segments
        m.limit_method = "ANGLE"
        m.angle_limit = math.radians(35)
        m.harden_normals = True
    return o


def box(name, size=(1, 1, 1), loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.01):
    """Box centred at loc; size in metres; rot in degrees; edges bevelled by `bevel` metres."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = (size,) * 3 if isinstance(size, (int, float)) else size
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    o = _obj(name, _mesh(name, bm, sharp_deg=35), loc, rot, 1, mat)
    return _bevel(o, min(bevel, 0.25 * min(sx, sy, sz)))


def sphere(name, radius=0.5, loc=(0, 0, 0), rot=(0, 0, 0), scale=1, mat=None, segments=48):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=max(8, segments // 2), radius=float(radius))
    return _obj(name, _mesh(name, bm), loc, rot, scale, mat)


def cone(name, r_bottom=0.5, r_top=0.0, height=1.0, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, segments=48, bevel=0.0):
    """Truncated cone along local Z, centred at loc (r_top = r_bottom gives a cylinder)."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=float(r_bottom),
                          radius2=float(r_top), depth=float(height))
    o = _obj(name, _mesh(name, bm, sharp_deg=40), loc, rot, 1, mat)
    return _bevel(o, min(bevel, 0.25 * height, 0.5 * max(r_bottom, r_top)))


def cylinder(name, radius=0.5, height=1.0, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, segments=48, bevel=0.005):
    return cone(name, radius, radius, height, loc, rot, mat, segments, bevel)


def plane(name, size=(1, 1), loc=(0, 0, 0), rot=(0, 0, 0), mat=None, subdiv=0):
    """Rectangle in the XY plane centred at loc (rot=(90, 0, 0) stands it up facing -Y)."""
    sx, sy = (size, size) if isinstance(size, (int, float)) else size
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=max(1, subdiv), y_segments=max(1, subdiv), size=0.5)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, 0))
    return _obj(name, _mesh(name, bm, smooth=False), loc, rot, 1, mat)


def _grid_mesh(name, P, closed_u=True, closed_v=False, smooth=True):
    """P: (nu, nv, 3) grid of points -> quad mesh."""
    nu, nv = P.shape[:2]
    verts = P.reshape(-1, 3).tolist()
    faces = []
    for i in range(nu if closed_u else nu - 1):
        for j in range(nv if closed_v else nv - 1):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            faces.append((a, b, ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv))
    me = bpy.data.meshes.new(str(name))
    me.from_pydata(verts, [], faces)
    me.validate()
    if smooth:
        me.shade_smooth()
    return me


def torus(name, major=0.5, minor=0.1, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, segments=64, ring=24):
    u = np.linspace(0, 2 * np.pi, segments, endpoint=False)[:, None]
    v = np.linspace(0, 2 * np.pi, ring, endpoint=False)[None, :]
    P = np.stack([(major + minor * np.cos(v)) * np.cos(u), (major + minor * np.cos(v)) * np.sin(u),
                  minor * np.sin(v) + 0 * u], -1)
    me = _grid_mesh(name, P, True, True)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    return _obj(name, me, loc, rot, 1, mat)


def lathe(name, profile, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, segments=64):
    """Surface of revolution around local Z from a profile [(radius, z), ...] listed bottom to top
    (bottles, vases, cups, lamp shades, bells, tees, posts). Radius 0 at an end closes it."""
    pr = np.asarray(profile, float)
    u = np.linspace(0, 2 * np.pi, segments, endpoint=False)[:, None]
    P = np.stack([pr[None, :, 0] * np.cos(u), pr[None, :, 0] * np.sin(u), pr[None, :, 1] + 0 * u], -1)
    me = _grid_mesh(name, P, True, False)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(50))
    return _obj(name, me, loc, rot, 1, mat)


def extrude(name, outline, depth=0.05, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.003):
    """Prism from a 2D outline [(x, y), ...] (counter-clockwise, metres) extruded `depth` along local Z
    (signs, panels, plates, cut-outs); rot=(90, 0, 0) stands it up facing -Y."""
    bm = bmesh.new()
    vs = [bm.verts.new((float(x), float(y), -depth / 2)) for x, y in outline]
    f = bm.faces.new(vs)
    bmesh.ops.recalc_face_normals(bm, faces=[f])
    if f.normal.z > 0:
        f.normal_flip()
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    bmesh.ops.translate(bm, vec=(0, 0, depth), verts=[e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = _obj(name, _mesh(name, bm, sharp_deg=35), loc, rot, 1, mat)
    return _bevel(o, min(bevel, 0.3 * depth))


def tube(name, points, radius=0.01, mat=None, closed=False, resolution=12):
    """Smooth tube through 3D points (cables, pipes, handles, rails, wires, stems)."""
    cu = bpy.data.curves.new(str(name), "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = float(radius)
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    cu.resolution_u = resolution
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = tuple(p)
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    sp.use_cyclic_u = closed
    return _obj(name, cu, (0, 0, 0), (0, 0, 0), 1, mat)


def blob(name, balls, mat=None, resolution=0.02, threshold=0.6):
    """Smooth organic shape from overlapping ellipsoids that melt together (bodies, heads, limbs, rocks, food):
    balls = [(x, y, z, r), ...] or [(x, y, z, rx, ry, rz), ...] in world metres."""
    mb = bpy.data.metaballs.new(str(name))
    mb.resolution = mb.render_resolution = float(resolution)
    mb.threshold = threshold
    k = 1.0 / 0.575       # threshold 0.6, stiffness 2: an isolated element's surface lies at 0.575 x its radius
    for b in balls:
        e = mb.elements.new()
        e.co = tuple(b[:3])
        if len(b) >= 6:
            e.type = "ELLIPSOID"
            r = max(b[3:6])
            e.radius = r * k
            e.size_x, e.size_y, e.size_z = b[3] / r, b[4] / r, b[5] / r
        else:
            e.radius = b[3] * k
        e.stiffness = 2.0
    return _obj(name, mb, (0, 0, 0), (0, 0, 0), 1, mat)


def text(name, body, size=0.1, loc=(0, 0, 0), rot=(90, 0, 0), mat=None, font="sans_bold", depth=0.0,
         align="CENTER"):
    """3D text (signs, labels, logos, licence plates); rot=(90, 0, 0) faces -Y; size = letter height in metres.
    Place it a few millimetres in front of the surface it is printed on."""
    cu = bpy.data.curves.new(str(name), "FONT")
    cu.body = str(body)
    cu.size = float(size)
    cu.extrude = float(depth)
    cu.align_x = align
    cu.align_y = "CENTER"
    path = os.path.join(FONT_ROOT, FONTS.get(font, FONTS["sans_bold"]))
    if os.path.exists(path):
        f = bpy.data.fonts.get(os.path.basename(path)) or bpy.data.fonts.load(path, check_existing=True)
        cu.font = f
    return _obj(name, cu, loc, rot, 1, mat)


def mesh_object(name, verts, faces, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, subdiv=0, smooth=True):
    me = bpy.data.meshes.new(str(name))
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.validate()
    if smooth:
        me.shade_smooth()
    o = _obj(name, me, loc, rot, 1, mat)
    if subdiv:
        m = o.modifiers.new("subdiv", "SUBSURF")
        m.levels = m.render_levels = int(subdiv)
    return o


def copy(obj, loc=None, rot=None, scale=None, name=None):
    """Linked duplicate (shares the mesh and material: cheap)."""
    o = obj.copy()
    if name:
        o.name = name
    if loc is not None:
        o.location = tuple(loc)
    if rot is not None:
        o.rotation_euler = _rot(rot)
    if scale is not None:
        o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else tuple(scale)
    return _link(o)


def height_at(x, y, default=0.0):
    """Height (z) of the highest surface at (x, y), e.g. to put objects or the camera on terrain()."""
    dg = bpy.context.evaluated_depsgraph_get()
    hit, p, *_ = bpy.context.scene.ray_cast(dg, Vector((float(x), float(y), 1e5)), Vector((0, 0, -1)))
    return p.z if hit else default


def scatter(obj, n, area=(-5, 5, -5, 5), scale=(0.8, 1.2), seed=0, avoid=(), on=None, z=0.0, tilt=0.0):
    """n linked copies of obj spread over area=(x0, x1, y0, y1) with random heading, scale and tilt (degrees);
    avoid = [(x, y, radius), ...]; on = an object to drop the copies onto (ray cast down), else height z.
    obj itself stays where it is (put the prototype out of view or use it as one of the copies)."""
    rng = random.Random(seed)
    x0, x1, y0, y1 = area
    dg = bpy.context.evaluated_depsgraph_get() if on is not None else None
    out = []
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if any((x - ax) ** 2 + (y - ay) ** 2 < ar ** 2 for ax, ay, ar in avoid):
            continue
        zz = z
        if on is not None:
            hit, p, *_ = bpy.context.scene.ray_cast(dg, Vector((x, y, 1e4)), Vector((0, 0, -1)))
            if not hit:
                continue
            zz = p.z + z
        s = rng.uniform(*scale)                                   # relative to the prototype's own scale
        out.append(copy(obj, (x, y, zz), (rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, 360)),
                        tuple(c * s for c in obj.scale), name=f"{obj.name}_{len(out) + 1}"))
    return out


def _as_mesh(obj):
    """Replace a metaball / curve / text object by an equivalent mesh object (particles need a mesh)."""
    if obj.type == "MESH":
        return obj
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    name, mw = obj.name, obj.matrix_world.copy()
    mats = list(getattr(obj.data, "materials", []) or [])
    bpy.data.objects.remove(obj, do_unlink=True)
    o = _link(bpy.data.objects.new(name, me))
    o.matrix_world = mw
    if not me.materials:
        for m in mats:
            me.materials.append(m)
    return o


def hair(obj, length=0.05, count=20000, color="#4a6b2a", color2=None, root=0.002, children=6, spread=0.3, curl=0.0,
         gravity=0.0, kind="grass", tip=0.0, rough=0.4, clump=0.0, show_emitter=True, seed=0, density_group=None):
    """Strands grown from the surface of a mesh object, rendered as real curves by Cycles:
    grass and lawns (on a ground patch near the camera), fur, hair, carpet pile, moss, fluff.
    count parents x `children` strands; length metres; root / tip radius metres; spread = random direction,
    curl = waviness, gravity = droop (0-1); kind "grass" (leafy shading) or "fur" (hair shading).
    A blob / tube / text object is converted to a mesh first (same name). Returns the particle system."""
    obj = _as_mesh(obj)
    mod = obj.modifiers.new(f"hair_{len(obj.particle_systems)}", "PARTICLE_SYSTEM")
    ps = mod.particle_system
    ps.seed = int(seed)
    st = ps.settings
    st.type = "HAIR"
    st.use_advanced_hair = True
    st.count = int(count)
    st.hair_step = 5
    st.render_step = 4
    st.use_hair_bspline = True
    st.emit_from = "FACE"
    st.use_even_distribution = True
    st.hair_length = float(length)        # = 4 * normal_factor; the direction factors below are absolute velocities
    v = float(length) / 4.0
    st.factor_random = float(spread) * v
    st.brownian_factor = 0.0
    st.render_type = "PATH"
    st.root_radius = 1.0
    st.tip_radius = float(tip) / max(float(root), 1e-6)
    st.radius_scale = float(root)
    st.shape = -0.2 if kind == "grass" else 0.0
    st.child_type = "INTERPOLATED" if children else "NONE"
    st.rendered_child_count = int(children)
    st.child_percent = min(int(children), 10)
    st.clump_factor = float(clump)
    st.roughness_1 = float(curl) * length
    st.roughness_1_size = 1.0
    st.roughness_endpoint = float(spread) * 0.5 * length
    st.child_length = 1.0
    st.child_length_threshold = 0.3
    if gravity:
        st.object_align_factor = (0.0, 0.0, -float(gravity) * v)  # strands lean downwards (droop, combed fur)
    m = _strand_material(f"{obj.name}_{kind}", color, color2 or color, kind, rough)
    obj.data.materials.append(m)
    st.material_slot = m.name
    obj.show_instancer_for_render = bool(show_emitter)
    if density_group:
        ps.vertex_group_density = density_group
    return ps


def _edge_fade_group(obj, fade):
    """Vertex group 'fade': 1 inside, falling smoothly to 0 at the outline of a flat patch."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    d = np.minimum(np.minimum(co[:, 0] - lo[0], hi[0] - co[:, 0]), np.minimum(co[:, 1] - lo[1], hi[1] - co[:, 1]))
    w = np.clip(d / max(fade, 1e-6), 0, 1)
    w = w * w * (3 - 2 * w)
    vg = obj.vertex_groups.new(name="fade")
    for i, wi in enumerate(w):
        vg.add([i], float(wi), "REPLACE")
    return vg


def lawn(area=(-5, 5, 0, 10), length=0.07, density=2500, color="#3f5c24", color2="#646a32", z=0.0, fade=2.0,
         name="lawn", seed=0):
    """Grass blades over area=(x0, x1, y0, y1) (put it where the camera sees the ground up close; ground("grass")
    continues beyond). density = blades per m2 (capped at about 150k blades); the edges fade out over `fade` m."""
    x0, x1, y0, y1 = area
    sx, sy = abs(x1 - x0), abs(y1 - y0)
    o = plane(name, (sx, sy), ((x0 + x1) / 2, (y0 + y1) / 2, z), subdiv=48)
    total = min(float(density) * sx * sy, 150000.0)
    ps = hair(o, length=length, count=int(max(100, total / 6)), color=color, color2=color2, children=6,
              show_emitter=False, seed=seed, kind="grass", spread=0.35, curl=0.15)
    if fade:
        _edge_fade_group(o, float(fade))
        ps.vertex_group_density = "fade"
        ps.vertex_group_length = "fade"
    return o


def _leaf_material(name, color):
    m = bpy.data.materials.new(name)
    m["photokit"] = 1
    m.use_nodes = True
    nt = m.node_tree
    T = _NT(nt)
    out = nt.nodes["Material Output"]
    b = nt.nodes["Principled BSDF"]
    oi = T.node("ShaderNodeObjectInfo")
    c = rgb(color)
    vary = T.maprange(oi.outputs["Random"], 0, 1, 0.6, 1.3)
    fc = T.node("ShaderNodeCombineColor")
    for i in range(3):
        T.link(vary, fc.inputs[i])
    col = T.mix(1.0, c, fc.outputs["Color"], blend="MULTIPLY")
    col = T.mix(T.maprange(oi.outputs["Random"], 0.7, 1.0, 0, 0.6), col, (c[0] * 1.5, c[1] * 1.2, c[2] * 0.5, 1))
    T.link(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.5
    tr = T.node("ShaderNodeBsdfTranslucent")
    T.link(col, tr.inputs["Color"])
    mx = T.node("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = 0.3
    T.link(b.outputs["BSDF"], mx.inputs[1])
    T.link(tr.outputs["BSDF"], mx.inputs[2])
    T.link(mx.outputs["Shader"], out.inputs["Surface"])
    return m


def _spray(name, size, conifer, mat_):
    """A twig carrying several leaves (or a fan of needles), about `size` metres long, along +Y."""
    verts, faces = [], []
    n = 9 if conifer else 7
    for j in range(n):
        t = (j + 1) / (n + 1)
        side = -1 if j % 2 else 1
        y0, z0 = t * size, 0.06 * size * math.sin(t * math.pi)
        if conifer:
            a = side * (0.5 + 0.4 * t)
            ln, w = 0.45 * size, 0.04 * size
        else:
            a = side * (0.7 + 0.2 * (j % 3))
            ln, w = (0.38 - 0.12 * t) * size, (0.17 - 0.05 * t) * size
        dx, dy = math.sin(a), math.cos(a) * 0.6
        px, py = -dy, dx                                   # leaf width direction
        k = len(verts)
        tip = (dx * ln, y0 + dy * ln, z0 + 0.08 * ln)
        mid = (dx * ln * 0.45, y0 + dy * ln * 0.45, z0 + 0.06 * ln)
        verts += [(0, y0, z0), (mid[0] + px * w, mid[1] + py * w, mid[2]), tip, (mid[0] - px * w, mid[1] - py * w, mid[2])]
        faces.append((k, k + 1, k + 2, k + 3))
    k = len(verts)                                        # the twig itself
    verts += [(-0.01 * size, 0, 0), (0.01 * size, 0, 0), (0.005 * size, size, 0.05 * size), (-0.005 * size, size, 0.05 * size)]
    faces.append((k, k + 1, k + 2, k + 3))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.validate()
    me.shade_smooth()
    me.materials.append(mat_)
    return me


def tree(name, loc=(0, 0, 0), height=8.0, kind="broadleaf", leaf_color=None, seed=0, bark_color="#4c463f",
         crown=None, leaves=5000):
    """A tree with a bark trunk, branches and a crown of separate leaves that let light through
    (kind broadleaf, conifer or bush). crown = (radius, height) of the crown in metres (default from height).
    Returns the trunk; the parts are named name_trunk, name_branch_*, name_leaf. For a wood or tree line call it
    in a loop with different seeds, heights and positions."""
    rng = random.Random(seed)
    x, y, z = loc
    h = float(height)
    conifer, bush = kind == "conifer", kind == "bush"
    leaf_color = leaf_color or ("#2c4426" if conifer else "#3f5c2a")
    bark = mat(f"{name}_bark", bark_color, "bark", scale=max(0.3, h / 10))
    trunk_h = h * (0.95 if conifer else 0.15 if bush else 0.6)
    r0 = h * (0.025 if conifer else 0.012 if bush else 0.03)
    trunk = cone(f"{name}_trunk", r0, r0 * 0.35, trunk_h, (x, y, z + trunk_h / 2), (rng.uniform(-3, 3), rng.uniform(-3, 3), 0),
                 mat=bark, segments=16)
    if conifer:
        cr, ch = crown or (h * 0.22, h * 0.8)
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=cr, radius2=0.02 * cr, depth=ch)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
        ccz = z + h - ch / 2
    else:
        cr, ch = crown or ((h * 0.45, h * 0.6) if bush else (h * 0.33, h * 0.5))
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        for v in bm.verts:                                   # lumpy ellipsoid
            n = v.co.normalized()
            lump = 1 + 0.18 * math.sin(3.1 * n.x + rng.uniform(0, 6)) * math.sin(2.7 * n.y + 1.3) + 0.1 * math.sin(5 * n.z)
            v.co = Vector((n.x * cr * lump, n.y * cr * lump, n.z * ch / 2 * lump))
        ccz = z + (ch / 2 if bush else h - ch / 2)
        for i in range(0 if bush else 5):                    # main branches into the crown
            a = rng.uniform(0, 2 * math.pi) + i * 1.25
            p0 = (x, y, z + trunk_h * rng.uniform(0.6, 0.95))
            p1 = (x + 0.5 * cr * math.cos(a), y + 0.5 * cr * math.sin(a), ccz + rng.uniform(-0.1, 0.25) * ch)
            p2 = (x + 0.85 * cr * math.cos(a + 0.3), y + 0.85 * cr * math.sin(a + 0.3), ccz + rng.uniform(0.0, 0.35) * ch)
            tube(f"{name}_branch_{i}", [p0, p1, p2], r0 * 0.35, mat=bark, resolution=6)
    me = bpy.data.meshes.new(f"{name}_crown")
    bm.to_mesh(me)
    bm.free()
    crown_obj = _obj(f"{name}_crown", me, (x, y, ccz), (0, 0, rng.uniform(0, 360)), 1, None)
    crown_obj.show_instancer_for_render = False
    # one leafy twig (or needle spray), instanced thousands of times through the crown volume
    size = min(0.6, max(0.12, h * (0.045 if conifer else 0.04)))
    leaf = _obj(f"{name}_leaf", _spray(f"{name}_leaf", size, conifer, _leaf_material(f"{name}_leaf", leaf_color)),
                (x, y, z - 1000), (0, 0, 0), 1, None)
    mod = crown_obj.modifiers.new("leaves", "PARTICLE_SYSTEM")
    ps = mod.particle_system
    ps.seed = int(seed)
    st = ps.settings
    st.type = "HAIR"
    st.count = int(leaves)
    st.emit_from = "VOLUME"
    st.distribution = "RAND"
    st.render_type = "OBJECT"
    st.instance_object = leaf
    st.particle_size = 1.0
    st.size_random = 0.5
    st.use_rotations = True
    st.rotation_mode = "NOR"
    st.rotation_factor_random = 1.0
    st.phase_factor_random = 2.0
    st.hair_length = 1.0          # instanced objects are scaled by the strand length: 1 keeps the leaf size
    st.use_advanced_hair = True
    return trunk


# ----------------------------------------------------------------------------- materials
_KINDS = {
    #            rough  metal  cvar  rvar  bump   bscale  extra
    "plastic":   (0.40, 0.0, 0.05, 0.10, 0.10, 1.0, {}),
    "paint":     (0.45, 0.0, 0.06, 0.12, 0.12, 1.0, {}),
    "metal":     (0.30, 1.0, 0.04, 0.12, 0.10, 1.0, {}),
    "chrome":    (0.06, 1.0, 0.01, 0.04, 0.03, 1.0, {}),
    "rust":      (0.85, 0.0, 0.35, 0.10, 0.60, 1.5, {}),
    "car_paint": (0.30, 0.3, 0.03, 0.05, 0.03, 1.0, {"Coat Weight": 1.0, "Coat Roughness": 0.04}),
    "wood":      (0.60, 0.0, 0.10, 0.12, 0.25, 1.0, {}),
    "bark":      (0.90, 0.0, 0.25, 0.08, 1.00, 2.0, {}),
    "stone":     (0.80, 0.0, 0.22, 0.10, 0.60, 1.5, {}),
    "rock":      (0.85, 0.0, 0.30, 0.10, 0.90, 2.0, {}),
    "concrete":  (0.90, 0.0, 0.18, 0.06, 0.45, 1.0, {}),
    "asphalt":   (0.92, 0.0, 0.15, 0.05, 0.55, 3.0, {}),
    "brick":     (0.85, 0.0, 0.25, 0.08, 0.40, 1.0, {}),
    "tile":      (0.25, 0.0, 0.05, 0.10, 0.10, 1.0, {}),
    "soil":      (0.95, 0.0, 0.25, 0.05, 0.80, 2.0, {}),
    "sand":      (0.90, 0.0, 0.15, 0.05, 0.50, 3.0, {}),
    "grass":     (0.70, 0.0, 0.22, 0.10, 0.60, 2.0, {}),
    "snow":      (0.60, 0.0, 0.04, 0.15, 0.35, 0.7, {"Subsurface Weight": 0.6, "Subsurface Scale": 0.05}),
    "water":     (0.03, 0.0, 0.02, 0.02, 0.15, 0.5, {"Transmission Weight": 1.0, "IOR": 1.333}),
    "glass":     (0.03, 0.0, 0.00, 0.05, 0.00, 1.0, {"Transmission Weight": 1.0, "IOR": 1.5}),
    "skin":      (0.45, 0.0, 0.08, 0.12, 0.15, 4.0, {"Subsurface Weight": 0.3, "Subsurface Scale": 0.012,
                                                     "Subsurface Radius": (1.0, 0.35, 0.2)}),
    "fabric":    (0.90, 0.0, 0.08, 0.05, 0.25, 6.0, {"Sheen Weight": 0.6, "Sheen Roughness": 0.4}),
    "fur":       (0.90, 0.0, 0.15, 0.05, 0.40, 6.0, {"Sheen Weight": 1.0, "Sheen Roughness": 0.3}),
    "leather":   (0.55, 0.0, 0.10, 0.12, 0.30, 4.0, {}),
    "rubber":    (0.85, 0.0, 0.05, 0.08, 0.20, 3.0, {}),
    "ceramic":   (0.15, 0.0, 0.03, 0.05, 0.05, 1.0, {"Coat Weight": 0.6, "Coat Roughness": 0.05}),
    "paper":     (0.90, 0.0, 0.05, 0.05, 0.15, 6.0, {}),
    "foliage":   (0.55, 0.0, 0.30, 0.15, 0.30, 4.0, {"Subsurface Weight": 0.15, "Subsurface Scale": 0.01}),
    "food":      (0.50, 0.0, 0.15, 0.15, 0.30, 4.0, {"Subsurface Weight": 0.2, "Subsurface Scale": 0.01}),
    "emission":  (0.50, 0.0, 0.00, 0.00, 0.00, 1.0, {}),
}


def _sock(node, name, kind=None, out=False):
    socks = node.outputs if out else node.inputs
    for s in socks:
        if s.name == name and (kind is None or s.type == kind) and s.enabled:
            return s
    for s in socks:
        if s.name == name and (kind is None or s.type == kind):
            return s
    raise KeyError(f"{node.bl_idname} has no socket {name!r}")


class _NT:
    """Tiny node-tree builder."""

    def __init__(self, tree):
        self.t, self.n, self.l = tree, tree.nodes, tree.links

    def node(self, kind, **props):
        nd = self.n.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def link(self, a, b):
        if isinstance(a, (int, float, tuple, list)):     # a constant: set the input instead of linking
            b.default_value = a
        else:
            self.l.new(a, b)

    def val(self, sock, v):
        sock.default_value = v

    def noise(self, vec, scale, detail=6.0, rough=0.55, distortion=0.0):
        nd = self.node("ShaderNodeTexNoise")
        self.link(vec, nd.inputs["Vector"])
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        nd.inputs["Distortion"].default_value = distortion
        return nd.outputs["Fac"]

    def math(self, op, a, b=None, clamp=False):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                nd.inputs[i].default_value = float(x)
            else:
                self.link(x, nd.inputs[i])
        return nd.outputs[0]

    def maprange(self, x, a, b, c, d, clamp=True):
        nd = self.node("ShaderNodeMapRange", clamp=clamp)
        self.link(x, nd.inputs["Value"])
        for k, v in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            nd.inputs[k].default_value = v
        return nd.outputs["Result"]

    def mix(self, fac, a, b, blend="MIX"):
        nd = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for sock, x in ((_sock(nd, "Factor", "VALUE"), fac), (_sock(nd, "A", "RGBA"), a), (_sock(nd, "B", "RGBA"), b)):
            if isinstance(x, (int, float, tuple, list)):
                sock.default_value = x
            else:
                self.link(x, sock)
        return _sock(nd, "Result", "RGBA", out=True)

    def ramp(self, fac, stops):
        nd = self.node("ShaderNodeValToRGB")
        self.link(fac, nd.inputs["Fac"])
        el = nd.color_ramp.elements
        for i, (p, c) in enumerate(stops):
            e = el[i] if i < len(el) else el.new(p)
            e.position, e.color = p, c
        return nd.outputs["Color"]


def _scaled(c, f):
    return (min(c[0] * f, 1.0), min(c[1] * f, 1.0), min(c[2] * f, 1.0), 1.0)


def mat(name, color="#808080", kind="plastic", rough=None, metal=None, wear=1.0, scale=1.0, color2=None,
        emission=0.0, **inputs):
    """Photographic material: Principled BSDF whose colour, roughness and micro-relief vary across the surface,
    with dirt in crevices. kind: plastic paint metal chrome rust car_paint wood bark stone rock concrete asphalt
    brick tile soil sand grass snow water glass skin fabric fur leather rubber ceramic paper foliage food emission.
    wear 0-2 scales all imperfections (0 = factory clean, 1 = normal use, 2 = old and dirty);
    scale multiplies the texture size; color2 = second colour (wood grain, brick mortar, rust under paint,
    grass dry patches); emission = strength for screens, lamps and signs; extra Principled inputs by name,
    e.g. mat("tyre", "#1c1c1c", "rubber", **{"Coat Weight": 0.2})."""
    if kind not in _KINDS:
        raise ValueError(f"mat(): unknown kind {kind!r}; use one of {', '.join(_KINDS)}")
    r0, m0, cvar, rvar, bump, bscale, extra = _KINDS[kind]
    rough = r0 if rough is None else float(rough)
    metal = m0 if metal is None else float(metal)
    w = max(0.0, float(wear))
    s = 1.0 / max(float(scale), 1e-3)
    base = rgb(color, hi=0.95 if metal > 0.5 else 0.9)
    alt = rgb(color2) if color2 is not None else None

    m = bpy.data.materials.new(str(name))
    m["photokit"] = 1
    m.use_nodes = True
    T = _NT(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Metallic"].default_value = metal
    for k, v in {**extra, **inputs}.items():
        sk = b.inputs[k]
        sk.default_value = (*v, 1.0)[:len(sk.default_value)] if isinstance(v, (tuple, list)) and hasattr(
            sk.default_value, "__len__") else v
    if kind == "emission" or emission:
        b.inputs["Emission Color"].default_value = base
        b.inputs["Emission Strength"].default_value = float(emission or 5.0)
    pos = T.node("ShaderNodeNewGeometry").outputs["Position"]
    big = T.noise(pos, 1.2 * s, 5, 0.55)        # blotches, stains, fading (metre scale)
    mid = T.noise(pos, 9 * s, 8, 0.6)           # smudges, wear
    fine = T.noise(pos, 90 * s * bscale, 6, 0.65)  # grain, pores, micro relief

    # colour: pattern by kind, then variation and crevice dirt
    if kind == "wood":
        wv = T.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
        T.link(pos, wv.inputs["Vector"])
        wv.inputs["Scale"].default_value = 6 * s
        wv.inputs["Distortion"].default_value = 6
        wv.inputs["Detail"].default_value = 4
        col = T.mix(wv.outputs["Fac"], base, alt or _scaled(base, 0.55))
    elif kind in ("brick", "tile"):
        br = T.node("ShaderNodeTexBrick", offset=0.5 if kind == "brick" else 0.0)
        T.link(pos, br.inputs["Vector"])
        br.inputs["Scale"].default_value = (4.4 if kind == "brick" else 3.3) * s
        br.inputs["Mortar Size"].default_value = 0.02
        br.inputs["Brick Width"].default_value = 0.5 if kind == "brick" else 0.3
        br.inputs["Row Height"].default_value = 0.25 if kind == "brick" else 0.3
        br.inputs["Color1"].default_value = base
        br.inputs["Color2"].default_value = _scaled(base, 0.8)
        br.inputs["Mortar"].default_value = alt or ((0.45, 0.43, 0.4, 1) if kind == "brick" else (0.6, 0.6, 0.58, 1))
        col = br.outputs["Color"]
    elif kind in ("grass", "soil", "sand", "snow") and alt is not None:     # ground: patches of 10-20 m
        col = T.mix(T.maprange(T.noise(pos, 0.07 * s, 4, 0.5), 0.5, 0.72, 0, 0.7), base, alt)
    elif kind in ("rust", "rock", "stone") and alt is not None:
        col = T.mix(T.maprange(big, 0.45, 0.6, 0, 1), base, alt)
    elif kind in ("rust",):
        col = T.mix(T.maprange(mid, 0.35, 0.65, 0, 1), base, _scaled(base, 0.45))
    elif alt is not None:
        col = T.mix(T.maprange(mid, 0.4, 0.6, 0, 1), base, alt)
    else:
        col = base
    if cvar * w > 0:
        f1 = T.maprange(big, 0.3, 0.7, 1 - cvar * w, 1 + 0.5 * cvar * w)
        f2 = T.maprange(fine, 0.3, 0.7, 1 - 0.5 * cvar * w, 1 + 0.25 * cvar * w)
        f = T.math("MULTIPLY", f1, f2)
        fc = T.node("ShaderNodeCombineColor")
        for i in range(3):
            T.link(f, fc.inputs[i])
        col = T.mix(1.0, col, fc.outputs["Color"], blend="MULTIPLY")
    if AO_DIRT and w > 0 and kind not in ("glass", "water", "emission", "snow"):
        ao = T.node("ShaderNodeAmbientOcclusion", samples=8, only_local=False)
        ao.inputs["Distance"].default_value = 0.08 * max(float(scale), 0.2)
        dirt = T.maprange(ao.outputs["AO"], 0.35, 1.0, min(0.55 * w, 0.9), 0.0)
        col = T.mix(dirt, col, _scaled(base, 0.35), blend="MIX")
    T.link(col, b.inputs["Base Color"])

    # roughness
    rr = T.maprange(mid, 0.3, 0.7, rough - rvar * w, rough + rvar * w)
    rr = T.math("ADD", rr, T.maprange(fine, 0, 1, -0.3 * rvar * w, 0.3 * rvar * w), clamp=True)
    if kind in ("glass", "water", "chrome"):
        rr = T.math("MAXIMUM", rr, 0.0, clamp=True)
    T.link(rr, b.inputs["Roughness"])

    # micro relief
    if bump * w > 0:
        h = fine
        if kind in ("stone", "rock", "concrete", "asphalt", "soil", "sand", "bark", "rust", "grass"):
            vo = T.node("ShaderNodeTexVoronoi", feature="F1")
            T.link(pos, vo.inputs["Vector"])
            vo.inputs["Scale"].default_value = 25 * s * bscale
            h = T.math("ADD", T.math("MULTIPLY", fine, 0.7), T.math("MULTIPLY", vo.outputs["Distance"], 0.3))
        if kind == "bark":
            h = T.math("ADD", h, T.math("MULTIPLY", T.noise(pos, 3 * s, 8, 0.7, distortion=4), 1.0))
        bp = T.node("ShaderNodeBump")
        bp.inputs["Strength"].default_value = min(1.0, bump * w)
        bp.inputs["Distance"].default_value = 0.002 * bscale
        T.link(h, bp.inputs["Height"])
        T.link(bp.outputs["Normal"], b.inputs["Normal"])
        if "Coat Weight" in extra:
            cb = T.node("ShaderNodeBump")
            cb.inputs["Strength"].default_value = 0.02 * w
            T.link(mid, cb.inputs["Height"])
            T.link(cb.outputs["Normal"], b.inputs["Coat Normal"])
    return m


def _strand_material(name, color, color2, kind, rough):
    m = bpy.data.materials.new(name)
    m["photokit"] = 1
    m.use_nodes = True
    T = _NT(m.node_tree)
    b = m.node_tree.nodes["Principled BSDF"]
    hi = T.node("ShaderNodeHairInfo")
    c1, c2 = rgb(color), rgb(color2)
    col = T.mix(hi.outputs["Random"], c1, c2)
    vary = T.maprange(hi.outputs["Random"], 0, 1, 0.65, 1.25)
    fc = T.node("ShaderNodeCombineColor")
    for i in range(3):
        T.link(vary, fc.inputs[i])
    col = T.mix(1.0, col, fc.outputs["Color"], blend="MULTIPLY")
    root = T.maprange(hi.outputs["Intercept"], 0, 0.6, 0.45, 1.0)   # darker near the root (self-shadowing)
    fr = T.node("ShaderNodeCombineColor")
    for i in range(3):
        T.link(root, fr.inputs[i])
    col = T.mix(1.0, col, fr.outputs["Color"], blend="MULTIPLY")
    T.link(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = float(rough)
    if kind == "grass":
        b.inputs["Subsurface Weight"].default_value = 0.2
        b.inputs["Subsurface Scale"].default_value = 0.005
    else:
        b.inputs["Sheen Weight"].default_value = 0.5
        b.inputs["Coat Weight"].default_value = 0.0
    return m


def auto_wear(amount=1.0):
    """Applied by the harness after the script (not for the model): subtle colour / roughness / relief variation
    on every Principled BSDF whose inputs are plain values and whose material is not from mat()
    (skipped when material["clean"] = True or scene["auto_wear"] = False). Returns the number of materials changed."""
    n = 0
    for m in bpy.data.materials:
        if not m.use_nodes or m.get("photokit") or m.get("clean") or m.users == 0:
            continue
        for b in [nd for nd in m.node_tree.nodes if nd.bl_idname == "ShaderNodeBsdfPrincipled"]:
            if float(b.inputs["Transmission Weight"].default_value) > 0.5 and not b.inputs["Transmission Weight"].is_linked:
                continue
            T = _NT(m.node_tree)
            pos = T.node("ShaderNodeNewGeometry").outputs["Position"]
            big, fine = T.noise(pos, 1.5, 5, 0.55), T.noise(pos, 80, 6, 0.65)
            changed = False
            bc = b.inputs["Base Color"]
            if not bc.is_linked:
                c = tuple(bc.default_value)
                f = T.math("MULTIPLY", T.maprange(big, 0.3, 0.7, 1 - 0.07 * amount, 1 + 0.035 * amount),
                           T.maprange(fine, 0.3, 0.7, 1 - 0.03 * amount, 1 + 0.015 * amount))
                fc = T.node("ShaderNodeCombineColor")
                for i in range(3):
                    T.link(f, fc.inputs[i])
                T.link(T.mix(1.0, c, fc.outputs["Color"], blend="MULTIPLY"), bc)
                changed = True
            ri = b.inputs["Roughness"]
            if not ri.is_linked:
                r = float(ri.default_value)
                T.link(T.maprange(big, 0.3, 0.7, max(0.0, r - 0.08 * amount), min(1.0, r + 0.08 * amount)), ri)
                changed = True
            ni = b.inputs["Normal"]
            if not ni.is_linked:
                bp = T.node("ShaderNodeBump")
                bp.inputs["Strength"].default_value = 0.05 * amount
                bp.inputs["Distance"].default_value = 0.001
                T.link(fine, bp.inputs["Height"])
                T.link(bp.outputs["Normal"], ni)
                changed = True
            n += changed
    return n


# ----------------------------------------------------------------------------- light, sky, camera
_SKIES = {
    #             elev  dust  air  ozone strength visibility_km
    "sunny":    (45.0, 1.0, 1.0, 1.0, 0.062, 30.0),     # strengths: a normally exposed photo at exposure 0
    "hazy":     (40.0, 5.0, 1.5, 1.0, 0.087, 8.0),
    "golden":   (6.0, 2.0, 1.0, 1.0, 0.29, 15.0),
    "low_sun":  (15.0, 1.5, 1.0, 1.0, 0.12, 20.0),
    "dusk":     (-2.0, 1.0, 1.0, 1.0, 4.6, 12.0),       # about 0.7 EV darker than average, like dusk photos
}


def sky(kind="sunny", sun_elev=None, sun_azim=210.0, clouds=0.0, visibility_km=None, strength=None, seed=0):
    """World lighting for outdoor photos. kind: sunny, hazy, golden (sun just above the horizon), low_sun,
    dusk (sun just below the horizon), overcast (bright grey sky, soft shadows), night (dark sky: add lamps).
    sun_azim: compass direction of the sun in degrees (0 = +Y, 90 = +X); light comes FROM there.
    Physical Nishita sky with the sun disc; distant objects get aerial haze from visibility_km (0 = off).
    clouds 0-1 adds a cloud layer."""
    sc = bpy.context.scene
    w = bpy.data.worlds.new(f"sky_{kind}")
    sc.world = w
    w.use_nodes = True
    T = _NT(w.node_tree)
    bg = w.node_tree.nodes["Background"]
    if kind in ("overcast", "night", "fog"):
        top, hor, st, vis = {"overcast": ((0.62, 0.66, 0.72), (0.78, 0.8, 0.82), 1.0, 6.0),
                             "fog": ((0.7, 0.72, 0.74), (0.75, 0.76, 0.77), 0.8, 0.6),
                             "night": ((0.002, 0.003, 0.008), (0.01, 0.012, 0.02), 1.0, 0.0)}[kind]
        tc = T.node("ShaderNodeTexCoord").outputs["Generated"]
        sep = T.node("ShaderNodeSeparateXYZ")
        T.link(tc, sep.inputs[0])
        col = T.mix(T.maprange(sep.outputs["Z"], -0.1, 0.6, 0, 1), (*hor, 1), (*top, 1))
        T.link(col, bg.inputs["Color"])
        bg.inputs["Strength"].default_value = st if strength is None else float(strength)
        sc["haze_km"] = vis if visibility_km is None else float(visibility_km)
        return w
    if kind not in _SKIES:
        raise ValueError(f"sky(): unknown kind {kind!r}; use sunny, hazy, golden, low_sun, dusk, overcast, fog or night")
    elev, dust, air, ozone, st, vis = _SKIES[kind]
    sk = T.node("ShaderNodeTexSky", sky_type="NISHITA")
    sk.sun_elevation = math.radians(elev if sun_elev is None else float(sun_elev))
    sk.sun_rotation = math.radians(90.0 - float(sun_azim))       # compass azimuth -> Blender sky rotation
    sk.dust_density, sk.air_density, sk.ozone_density = dust, air, ozone
    sk.sun_disc = True
    sk.sun_size = math.radians(0.545)
    sky_col = sk.outputs["Color"]
    if clouds and clouds > 0:
        sky_col = _cloud_layer(T, sky_col, float(clouds), seed)
    T.link(sky_col, bg.inputs["Color"])
    bg.inputs["Strength"].default_value = st if strength is None else float(strength)
    sc["haze_km"] = vis if visibility_km is None else float(visibility_km)
    return w


def _cloud_layer(T, sky_col, coverage, seed):
    tc = T.node("ShaderNodeTexCoord").outputs["Generated"]
    sep = T.node("ShaderNodeSeparateXYZ")
    T.link(tc, sep.inputs[0])
    z = T.math("MAXIMUM", sep.outputs["Z"], 0.02)
    cx, cy = T.math("DIVIDE", sep.outputs["X"], z), T.math("DIVIDE", sep.outputs["Y"], z)   # plane at cloud height
    comb = T.node("ShaderNodeCombineXYZ")
    T.link(cx, comb.inputs[0])
    T.link(cy, comb.inputs[1])
    comb.inputs[2].default_value = 0.37 * seed
    n = T.noise(comb.outputs[0], 0.35, 12, 0.58, distortion=0.3)
    dens = T.maprange(n, 0.62 - 0.3 * coverage, 0.78 - 0.25 * coverage, 0, 1)
    fade = T.maprange(sep.outputs["Z"], 0.0, 0.12, 0, 1)          # clouds thin out into the horizon haze
    dens = T.math("MULTIPLY", dens, fade)
    shade = T.maprange(T.noise(comb.outputs[0], 0.9, 6, 0.6), 0.3, 0.7, 0.55, 1.0)   # darker cloud bases
    hs = T.node("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = 0.15
    hs.inputs["Value"].default_value = 2.4
    T.link(sky_col, hs.inputs["Color"])
    fc = T.node("ShaderNodeCombineColor")
    for i in range(3):
        T.link(shade, fc.inputs[i])
    cloud = T.mix(1.0, hs.outputs["Color"], fc.outputs["Color"], blend="MULTIPLY")
    return T.mix(dens, sky_col, cloud)


def world(color="#808080", strength=1.0):
    """Plain world light / background (indoor rooms, studio): a dim colour that fills the shadows."""
    w = bpy.data.worlds.new("world")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = rgb(color, lo=0, hi=None)
    bg.inputs["Strength"].default_value = float(strength)
    bpy.context.scene["haze_km"] = 0.0
    return w


def _aim(o, target, roll=0.0):
    q = (Vector(target) - o.location).to_track_quat("-Z", "Y")
    if roll:
        q = q @ Quaternion((0.0, 0.0, 1.0), math.radians(float(roll)))   # around the viewing axis
    o.rotation_euler = q.to_euler()
    return o


def camera(pos, target, lens=35.0, fstop=4.0, focus=None, roll=0.0, sensor=36.0, name="camera"):
    """Camera at pos looking at target (metres); lens = focal length in mm on a 36 mm sensor (24-35 wide,
    50 normal, 85-200 tele); fstop = aperture (1.4-2.8 shallow focus, 8-16 everything sharp, None = no depth
    of field); focus = focus distance in metres (default: the target); roll = tilt in degrees."""
    cd = bpy.data.cameras.new(name)
    cd.lens = float(lens)
    cd.sensor_width = float(sensor)
    cd.clip_start, cd.clip_end = 0.01, 1e5
    o = _link(bpy.data.objects.new(name, cd))
    o.location = tuple(pos)
    _aim(o, target, roll)
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = float(fstop)
        cd.dof.focus_distance = float(focus) if focus else (Vector(target) - Vector(pos)).length
    bpy.context.scene.camera = o
    return o


def _light(name, kind, loc, power, color, k, **props):
    ld = bpy.data.lights.new(str(name), kind)
    ld.energy = float(power)
    ld.color = (kelvin(k) if color is None else rgb(color, lo=0, hi=None))[:3]
    for a, v in props.items():
        setattr(ld, a, v)
    o = _link(bpy.data.objects.new(str(name), ld))
    o.location = tuple(loc)
    return o


def area_light(name, loc, target, size=1.0, power=200.0, kelvin_k=5000, color=None, size_y=None):
    """Soft rectangular light (windows, softboxes, ceiling panels, screens): power in watts."""
    o = _light(name, "AREA", loc, power, color, kelvin_k, size=float(size),
               shape="RECTANGLE" if size_y else "SQUARE", size_y=float(size_y or size))
    return _aim(o, target)


def point_light(name, loc, power=60.0, radius=0.05, kelvin_k=2800, color=None):
    """Bulb (power in watts; 2700-3000 K tungsten, 4000 K neutral, 6500 K daylight LED)."""
    return _light(name, "POINT", loc, power, color, kelvin_k, shadow_soft_size=float(radius))


def spot_light(name, loc, target, power=500.0, angle=40.0, blend=0.3, radius=0.05, kelvin_k=3200, color=None):
    """Spotlight / stage light / street lamp cone (angle in degrees)."""
    o = _light(name, "SPOT", loc, power, color, kelvin_k, spot_size=math.radians(angle), spot_blend=float(blend),
               shadow_soft_size=float(radius))
    return _aim(o, target)


def flash(power=25.0, kelvin_k=5600):
    """On-camera flash: a small bright light just above the lens (call after camera())."""
    cam = bpy.context.scene.camera
    if cam is None:
        raise RuntimeError("flash(): create the camera first")
    up = cam.rotation_euler.to_matrix() @ Vector((0, 0.08, 0))
    o = _light("flash", "AREA", cam.location + up, power, None, kelvin_k, size=0.04)
    o.rotation_euler = cam.rotation_euler.copy()
    return o


def stand_in(*objs):
    """Hide objects from the camera (and from mirror reflections) but keep their shadows and bounce light: a
    placeholder for a subject that is painted afterwards with Canvas2D. The harness reports each stand-in's screen
    box and outline (standIns in the paint-over). Returns the object (or the list of objects)."""
    out = []
    for o in objs:
        for x in (o if isinstance(o, (list, tuple)) else [o]):
            x.visible_camera = False
            x.visible_glossy = False
            x.visible_transmission = False
            x["stand_in"] = True
            out.append(x)
    return out[0] if len(out) == 1 else out


SUBJECT = None          # set by the runner when the harness has a subject painting: {"path": ..., "aspect": w / h}


def subject_card(loc=(0, 0, 0), height=0.3, pose="upright", tint="#ffffff", brightness=1.0, name="subject"):
    """Place the painted subject (painted before the 3D scene) as a card: `height` = its real-world height in metres
    (pose flat: its depth on the ground); loc = where the middle of its bottom edge touches the ground or surface
    (pose flat: its centre). pose upright: vertical, turned towards the camera; facing: tilted to face the camera
    (camera looking down at an upright subject); flat: lying on the surface, its top pointing away from the camera.
    The card is invisible to the camera but casts the subject's shadow; after the render the harness lays the painting
    onto the card's exact screen position, multiplied by tint and brightness (to match the scene's light)."""
    if SUBJECT is None:
        raise RuntimeError("subject_card(): there is no subject painting (paint it with javascript first)")
    if pose not in ("upright", "facing", "flat"):
        raise ValueError("subject_card(): pose must be upright, facing or flat")
    h = float(height)
    w = h * float(SUBJECT["aspect"])
    if pose == "flat":
        verts = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)]
    else:
        verts = [(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for li, (u, v) in zip(range(4), ((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[li].uv = (u, v)
    m = bpy.data.materials.new(name + "_card")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(SUBJECT["path"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    me.materials.append(m)
    o = _link(bpy.data.objects.new(name, me))
    o.location = tuple(loc)
    o.visible_camera = False
    o.visible_glossy = False
    o.visible_transmission = False
    o["subject_card"] = pose
    if isinstance(tint, str):
        t = tint.lstrip("#")
        t = "".join(ch * 2 for ch in t) if len(t) == 3 else t
        tint = [int(t[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    tint = [float(v) / (255 if max(tint[:3]) > 1 else 1) for v in tint[:3]]
    o["card_tint"] = tint
    o["card_brightness"] = float(brightness)
    return o


CAPTURE = {"sharpness": ("sharp", "soft", "blurry"), "resolution": ("high", "medium", "low"),
           "noise": ("none", "low", "medium", "high"), "saturation": ("muted", "normal", "vivid"),
           "jpeg": ("high", "medium", "low")}


def capture(sharpness="sharp", resolution="high", noise="low", saturation="normal", jpeg="high"):
    """How the photo was taken, applied by the harness after the render (lens softness, sensor resolution and
    noise, colour saturation, JPEG compression): e.g. capture("soft", "medium", "medium", "normal", "medium")
    for an old compact camera snapshot. Without a call: a sharp, clean, high-quality photo."""
    import json
    c = {"sharpness": sharpness, "resolution": resolution, "noise": noise, "saturation": saturation, "jpeg": jpeg}
    for k, v in c.items():
        if v not in CAPTURE[k]:
            raise ValueError(f"capture(): {k} must be one of {', '.join(CAPTURE[k])}, not {v!r}")
    bpy.context.scene["capture"] = json.dumps(c)
    return c


def ground(kind="grass", color=None, size=20000.0, z=0.0, color2=None, wear=1.0, name="ground"):
    """Large ground plane reaching the horizon with a photographic material (kinds as mat(): grass, soil, sand,
    snow, asphalt, concrete, stone, rock, tile, wood, water, ...). For grass blades near the camera add
    hair(plane("lawn", ...), ...) on a small patch in front of the lens."""
    defaults = {"grass": "#47602a", "soil": "#5a4632", "sand": "#c2a878", "snow": "#eef2f6", "asphalt": "#3a3a3a",
                "concrete": "#8d8a84", "stone": "#7d776d", "rock": "#6b655c", "tile": "#b5b0a6", "wood": "#7a5636",
                "water": "#1f3a3f", "brick": "#8b4a36", "paint": "#808080", "fabric": "#6a5a50"}
    c2 = color2 if color2 is not None else {"grass": "#62663a", "soil": "#3e3024", "rock": "#8a8478",
                                            "stone": "#5e5850"}.get(kind)
    m = mat(f"{name}_{kind}", color or defaults.get(kind, "#808080"), kind, color2=c2, wear=wear)
    return plane(name, (size, size), (0, 0, z), mat=m)

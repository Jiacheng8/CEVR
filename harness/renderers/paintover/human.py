"""Procedural human for the paint-over / Blender harness: pure geometry and shader nodes.

No learned model of any kind (no diffusion / GAN / VAE / NeRF, no 3D morphable face model such as FLAME or
BFM, no scanned or sculpted asset, no image). Every shape comes from the analytic signed-distance function
below, whose constants are classical drawing proportions (Loomis head construction: face in thirds, eyes
on the mid line one eye-width apart, ...), written by hand.

Head: a smooth SDF (cranium, face mass, jaw, chin, cheekbones, brow ridge, nose, lips, eyelids, minus eye
sockets / nostrils / mouth line) meshed by projecting the vertices of a dense icosphere radially onto the
zero level set (numpy, vectorised). Eyes: sclera with a front opening, iris disc, clear cornea dome. Skin:
subsurface scattering, colour / roughness variation from per-vertex attributes, pore bump. Hair, eyebrows:
Blender hair curves with the Principled Hair BSDF.

Head-local frame: metres, +Z up, the face looks toward -Y, origin at the head centre (between the ears,
at eye height).
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

# ----------------------------------------------------------------------------- SDF primitives (numpy)


def _ell(p, c, r):
    """Approximate signed distance to an axis-aligned ellipsoid (centre c, radii r); p: (N, 3)."""
    q = (p - np.asarray(c)) / np.asarray(r)
    k = np.linalg.norm(q, axis=1)
    return (k - 1.0) * np.min(r)


def _cap(p, a, b, r):
    """Capsule from a to b, radius r."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=1) - r


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def _smax(a, b, k):
    return -_smin(-a, -b, k)


# ----------------------------------------------------------------------------- head shape

EYE_X, EYE_Y, EYE_R = 0.031, -0.0695, 0.0118     # eyeball centre (+-x, depth) and radius, head frame

DEFAULT_FACE = dict(
    sex=0.0,          # 0 male .. 1 female (softer jaw, smaller brow ridge, fuller lips)
    age=35,           # years: skin bump strength
    width=1.0,        # face width multiplier (broad face > 1)
    jaw=1.0,          # jaw width multiplier
    fat=0.0,          # 0..1 fuller cheeks and chin
    nose=1.0,         # nose size multiplier
    smile=0.0,        # 0..1 mouth corners up, cheeks raised
    squint=0.0,       # 0..1 narrower eye opening
    mouth_open=0.0,   # 0..1
)


def head_sdf(p, f):
    """Signed distance of the head (without ears) at points p (N, 3) for face parameters f."""
    W, J, fat, sx = f["width"], f["jaw"], f["fat"], f["sex"]
    nz = f["nose"]
    sm, sq, mo = f["smile"], f["squint"], f["mouth_open"]
    male = 1 - sx
    d = _ell(p, (0, 0.012, 0.028), (0.073 * W, 0.094, 0.098))                       # cranium
    d = _smin(d, _ell(p, (0, -0.034, -0.038), (0.058 * W * J, 0.066, 0.078)), 0.03)  # face mass + jaw
    d = _smin(d, _ell(p, (0, -0.072, -0.100), (0.021 + 0.006 * fat, 0.017, 0.017 + 0.004 * fat)), 0.02)  # chin
    for s in (-1, 1):
        d = _smin(d, _ell(p, (s * 0.047 * W * J, -0.012, -0.072), (0.016 + 0.006 * fat, 0.03, 0.022)), 0.02)   # jaw angle
        d = _smin(d, _ell(p, (s * 0.045 * W, -0.062 + 0.003 * sm, -0.016 + 0.004 * sm),
                          (0.019 + 0.004 * fat, 0.017 + 0.003 * sm + 0.003 * fat, 0.015)), 0.012)            # cheekbone
        d = _smin(d, _ell(p, (s * 0.04 * W, -0.06, -0.05), (0.02, 0.016 + 0.006 * fat, 0.022)), 0.015)      # cheek
    d = _smin(d, _ell(p, (0, -0.079, 0.026), (0.052 * W, 0.011 + 0.003 * male, 0.011)), 0.016)   # brow ridge
    for s in (-1, 1):                                                                             # eye sockets
        d = _smax(d, -_ell(p, (s * EYE_X, -0.088, 0.001), (0.0165, 0.015, 0.0125)), 0.007)
    # eyelids: caps of a sphere just larger than the eyeball, above / below almond-shaped lid lines that meet
    # at the corners (slight upward tilt toward the outer corner)
    open_up = 0.0080 * (1 - 0.55 * sq)
    open_dn = 0.0057 * (1 - 0.35 * sq)
    for s in (-1, 1):
        c = np.array([s * EYE_X, EYE_Y, 0.0])
        lid = np.linalg.norm(p - c, axis=1) - (EYE_R + 0.0007)
        rel = p - c
        u = np.clip(rel[:, 0] * s / 0.0135, -1.6, 1.6)          # -1 inner corner .. +1 outer corner
        tilt = 0.0012 * u
        z_up = tilt + open_up * (1 - u ** 2) - 0.0006
        z_dn = tilt - open_dn * (1 - u ** 2) + 0.0006
        d = _smin(d, _smax(lid, -(rel[:, 2] - z_up), 0.0012), 0.003)
        d = _smin(d, _smax(lid, rel[:, 2] - z_dn, 0.0012), 0.003)
    # nose: bridge, tip, wings; nostrils under the tip
    tip = (0, -0.104 - 0.012 * nz, -0.043)
    d = _smin(d, _cap(p, (0, -0.088, 0.006), (0, -0.1 - 0.01 * nz, -0.036), 0.0065 * nz), 0.008)
    d = _smin(d, _ell(p, tip, (0.0105 * nz, 0.011 * nz, 0.0095 * nz)), 0.007)
    for s in (-1, 1):
        d = _smin(d, _ell(p, (s * 0.0125 * nz, -0.093 - 0.006 * nz, -0.0465), (0.0068 * nz, 0.0075, 0.0062)), 0.007)
        d = _smax(d, -_ell(p, (s * 0.0062 * nz, -0.0985 - 0.008 * nz, -0.0515), (0.0032, 0.0042, 0.0016)), 0.0012)
    # lips: upper, lower, mouth line (curved up at the corners when smiling)
    d = _smin(d, _ell(p, (0, -0.0925, -0.0645), (0.0235 + 0.002 * sm, 0.0095, 0.0065 + 0.001 * sx)), 0.006)
    d = _smin(d, _ell(p, (0, -0.0905, -0.0775 - 0.004 * mo), (0.021 + 0.002 * sm, 0.0095, 0.0075 + 0.0015 * sx)), 0.006)
    xs = np.clip(p[:, 0] / 0.026, -1.2, 1.2)
    mouth_z = -0.0705 - 0.003 * mo + 0.0045 * sm * xs ** 2
    slit = np.maximum(np.abs(p[:, 2] - mouth_z) - 0.0006 - 0.005 * mo, np.abs(p[:, 0]) - 0.0245 - 0.002 * sm)
    slit = np.maximum(slit, -(p[:, 1] + 0.085))          # only cut the front of the mouth
    d = _smax(d, -slit, 0.0012)
    d = _smax(d, -_cap(p, (0, -0.102, -0.051), (0, -0.1, -0.06), 0.0018), 0.002)    # philtrum groove
    d = _smin(d, _cap(p, (0, 0.008, -0.07), (0, 0.02, -0.22), 0.054 - 0.004 * sx + 0.008 * fat), 0.03)   # neck
    return d


def _icosphere_dirs(subdiv=6):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    verts = np.array([v.co[:] for v in bm.verts])
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return verts / np.linalg.norm(verts, axis=1, keepdims=True), faces


def mesh_head_sdf(f, subdiv=6, center=(0, 0.0, -0.02)):
    """Project icosphere vertices radially (from `center`) onto the outermost zero crossing of head_sdf."""
    dirs, faces = _icosphere_dirs(subdiv)
    c = np.asarray(center)
    n = len(dirs)
    r_hi = np.zeros(n)
    r_lo = np.full(n, 0.3)
    found = np.zeros(n, bool)
    prev = 0.3
    for r in np.linspace(0.3, 0.0, 241)[1:]:
        hit = (head_sdf(c + dirs * r, f) < 0) & ~found
        r_lo[hit] = prev
        r_hi[hit] = r
        found |= hit
        prev = r
        if found.all():
            break
    for _ in range(22):
        mid = 0.5 * (r_lo + r_hi)
        inside = head_sdf(c + dirs * mid[:, None], f) < 0
        r_hi = np.where(inside, mid, r_hi)
        r_lo = np.where(inside, r_lo, mid)
    return c + dirs * (0.5 * (r_lo + r_hi))[:, None], faces


# ----------------------------------------------------------------------------- materials


def _lin(c):
    return tuple(x ** 2.2 for x in c)


def _skin_material(name, tone=(0.80, 0.56, 0.45), age=35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tint = nt.nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "skin_tint"            # rgb multiplier per vertex (redness, lips, creases, scalp)
    tint.attribute_type = "GEOMETRY"
    rough = nt.nodes.new("ShaderNodeAttribute")
    rough.attribute_name = "skin_rough"
    rough.attribute_type = "GEOMETRY"
    base = nt.nodes.new("ShaderNodeRGB")
    base.outputs[0].default_value = (*_lin(tone), 1)
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(base.outputs[0], mul.inputs["A"])
    nt.links.new(tint.outputs["Color"], mul.inputs["B"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")        # blotchy low-frequency variation
    nz.inputs["Scale"].default_value = 60.0
    nz.inputs["Detail"].default_value = 4.0
    blot = nt.nodes.new("ShaderNodeMix")
    blot.data_type = "RGBA"
    blot.blend_type = "OVERLAY"
    blot.inputs["Factor"].default_value = 0.12
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(mul.outputs["Result"], blot.inputs["A"])
    nt.links.new(nz.outputs["Color"], blot.inputs["B"])
    nt.links.new(blot.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 0.25
    b.inputs["Subsurface Scale"].default_value = 0.004
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    b.inputs["Specular IOR Level"].default_value = 0.5
    nt.links.new(rough.outputs["Fac"], b.inputs["Roughness"])
    pores = nt.nodes.new("ShaderNodeTexVoronoi")   # pores + fine wrinkles
    pores.inputs["Scale"].default_value = 1400.0
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 300.0
    fine.inputs["Detail"].default_value = 6.0
    addh = nt.nodes.new("ShaderNodeMath")
    addh.operation = "ADD"
    nt.links.new(tc.outputs["Object"], pores.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    nt.links.new(pores.outputs["Distance"], addh.inputs[0])
    nt.links.new(fine.outputs["Fac"], addh.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25 + 0.004 * max(age - 30, 0)
    bump.inputs["Distance"].default_value = 0.0002
    nt.links.new(addh.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def _simple(name, color, rough=0.5, metal=0.0, coat=0.0, transmission=0.0, ior=1.45):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Transmission Weight"].default_value = transmission
    b.inputs["IOR"].default_value = ior
    return m


def _iris_material(name, eye_color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")          # iris radius -> 1 in object coordinates
    r_iris = EYE_R * math.sqrt(1 - 0.84 ** 2)
    mp.inputs["Scale"].default_value = (1 / r_iris,) * 3
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    gr = nt.nodes.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"                  # 1 at the centre .. 0 at the rim
    nt.links.new(mp.outputs["Vector"], gr.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.01, 0.008, 0.006, 1)                  # limbal ring
    e = els.new(0.15)
    e.color = (*[c * 0.7 for c in _lin(eye_color)], 1)
    e = els.new(0.55)
    e.color = (*[min(1.0, c * 1.4) for c in _lin(eye_color)], 1)
    e = els.new(0.6)
    e.color = (0.003, 0.003, 0.003, 1)                                             # pupil
    els[1].position, els[1].color = 1.0, (0.003, 0.003, 0.003, 1)
    nt.links.new(gr.outputs["Fac"], ramp.inputs["Fac"])
    wave = nt.nodes.new("ShaderNodeTexWave")        # radial fibres
    wave.wave_type = "RINGS"
    wave.rings_direction = "SPHERICAL"
    wave.inputs["Scale"].default_value = 1.0
    wave.inputs["Distortion"].default_value = 8
    wave.inputs["Detail"].default_value = 4
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.2
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(wave.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.4
    return m


def _hair_material(name, melanin=0.85, redness=0.3, rough=0.32):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type == "BSDF_PRINCIPLED":
            nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "MELANIN"
    h.inputs["Melanin"].default_value = melanin
    h.inputs["Melanin Redness"].default_value = redness
    h.inputs["Roughness"].default_value = rough
    h.inputs["Radial Roughness"].default_value = 0.4
    nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def hair_colour(melanin, redness):
    """Approximate albedo of hair with this melanin, used to tint the scalp under the hair."""
    dark = 1 - melanin
    return (0.08 + 0.55 * dark + 0.06 * redness, 0.06 + 0.45 * dark, 0.05 + 0.35 * dark)


# ----------------------------------------------------------------------------- hair curves


def hair_object(name, roots, dirs, lengths, n_seg=6, radius=0.00005, gravity=0.0, curl=0.0, seed=0, material=None,
                follow=None, lift=0.0015):
    """Strands from roots (N,3) along dirs (N,3), bent by gravity (per segment) and noise (curl).
    follow: optional (N,3) root normals; strand points are kept at least `lift`*i above the root's tangent
    plane so short hair lies on the scalp without sinking into it."""
    rng = np.random.default_rng(seed)
    N = len(roots)
    pts = np.zeros((N, n_seg + 1, 3))
    pts[:, 0] = roots
    d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    seg = (lengths / n_seg)[:, None]
    p = roots.copy()
    for i in range(1, n_seg + 1):
        d = d + np.array([0, 0, -gravity]) + curl * rng.normal(size=(N, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = p + d * seg
        if follow is not None:
            off = ((p - roots) * follow).sum(1)
            p = p + follow * np.clip(lift * i - off, 0, None)[:, None]
        pts[:, i] = p
    c = bpy.data.hair_curves.new(name)
    c.add_curves([n_seg + 1] * N)
    c.position_data.foreach_set("vector", pts.reshape(-1).astype(np.float32))
    rad = c.attributes.new("radius", "FLOAT", "POINT")
    taper = np.linspace(1.0, 0.3, n_seg + 1)
    rad.data.foreach_set("value", np.tile(radius * taper, N).astype(np.float32))
    o = bpy.data.objects.new(name, c)
    bpy.context.collection.objects.link(o)
    if material:
        c.materials.append(material)
    return o


# ----------------------------------------------------------------------------- the head


def _ear(name, s, width, material):
    """Ear: a thin curved plate with a rolled rim (helix) and a lobe, tilted back."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        r = math.sqrt(y * y + z * z)
        rim = 0.35 * math.exp(-((r - 0.85) / 0.12) ** 2)          # rolled outer rim
        cup = 0.4 * max(0.0, 1 - (r / 0.6) ** 2)                    # concha hollow
        thick = 0.0045 * (0.6 + rim - cup)
        lobe = 0.0035 * math.exp(-((z + 0.8) / 0.25) ** 2)
        v.co = Vector((thick * x, 0.0165 * y + lobe * 0.3, 0.031 * z))
    e = bpy.data.meshes.new(f"{name}_ear")
    bm.to_mesh(e)
    bm.free()
    for poly in e.polygons:
        poly.use_smooth = True
    ear = bpy.data.objects.new(f"{name}_ear_{'L' if s > 0 else 'R'}", e)
    bpy.context.collection.objects.link(ear)
    ear.location = (s * 0.0738 * width, 0.008, -0.012)
    ear.rotation_euler = (math.radians(-16), 0, math.radians(s * 20))
    n = len(e.vertices)
    ca = e.color_attributes.new("skin_tint", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.tile([1.0, 0.86, 0.84, 1.0], n).astype(np.float32))
    ra = e.attributes.new("skin_rough", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.full(n, 0.5, np.float32))
    e.materials.append(material)
    return ear


def make_head(name="head", face=None, skin_tone=(0.80, 0.56, 0.45), eye_color=(0.30, 0.20, 0.10),
              hair=None, brows=True, stubble=0.0, subdiv=6, seed=1):
    """Build a head in the head-local frame. Returns {'root': empty, 'objects': [...], 'skin': obj, 'face': params}.
    hair: None or dict(style='crop'|'long'|'none', melanin=0.85, redness=0.3, length=..., density=1.0)."""
    f = dict(DEFAULT_FACE)
    f.update(face or {})
    rng = np.random.default_rng(seed)
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    objs = []

    P, faces = mesh_head_sdf(f, subdiv=subdiv)
    me = bpy.data.meshes.new(name + "_skin")
    me.from_pydata([tuple(v) for v in P], [], faces)
    me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    skin = bpy.data.objects.new(name + "_skin", me)
    bpy.context.collection.objects.link(skin)
    skin.parent = root
    objs.append(skin)
    nrm = np.array([v.normal[:] for v in me.vertices])

    # scalp region (where hair grows): above a hairline that dips at the temples, not on the face
    ang = np.arctan2(P[:, 0], -P[:, 1])
    hairline = 0.05 + 0.012 * (np.abs(P[:, 0]) / 0.07) ** 2 + 0.0012 * np.sin(9 * ang + seed) + 0.0008 * np.sin(23 * ang)
    hairline += 0.012 * np.exp(-((np.abs(P[:, 0]) - 0.045) / 0.012) ** 2)        # temples recede a little
    back = np.clip((P[:, 1] + 0.02) / 0.05, 0, 1)
    scalp = (P[:, 2] > hairline - 0.066 * back) & (P[:, 2] > -0.06) & \
        ~((np.abs(P[:, 0]) > 0.06) & (P[:, 2] < 0.035) & (P[:, 1] < 0.03))
    has_hair = bool(hair) and hair.get("style", "crop") != "none"

    def g(c, r):
        return np.exp(-np.sum(((P - np.asarray(c)) / np.asarray(r)) ** 2, axis=1))
    red = sum(0.5 * g((s * 0.045, -0.07, -0.03), (0.022, 0.03, 0.022)) for s in (-1, 1))
    red = red + 0.6 * g((0, -0.115, -0.045), (0.014, 0.02, 0.012))
    lips = g((0, -0.092, -0.071), (0.022, 0.02, 0.011))
    mline = g((0, -0.095, -0.0705), (0.024, 0.02, 0.0018))
    crease = sum(g((s * EYE_X, -0.083, 0.0095), (0.013, 0.014, 0.0035)) for s in (-1, 1))
    lidline = sum(g((s * EYE_X, -0.081, 0.006), (0.012, 0.012, 0.0018)) for s in (-1, 1))
    beard = stubble * np.clip(1.0 - g((0, -0.09, -0.071), (0.02, 0.05, 0.012)) * 1.2, 0, 1) * \
        g((0, -0.06, -0.085), (0.055, 0.06, 0.035)) * (P[:, 1] < -0.02)
    tint = np.ones((len(P), 3))
    tint[:, 1] -= 0.14 * red + 0.38 * lips
    tint[:, 2] -= 0.12 * red + 0.3 * lips
    tint[:, 0] -= 0.06 * lips
    tint *= (1 - 0.45 * mline)[:, None]
    under = sum(g((s * EYE_X, -0.08, -0.012), (0.014, 0.02, 0.006)) for s in (-1, 1))
    tint[:, 0] -= 0.05 * under
    tint[:, 1] -= 0.08 * under
    tint[:, 2] -= 0.02 * under
    tint *= (1 - 0.25 * crease - 0.35 * lidline)[:, None]
    tint *= (1 - 0.45 * beard)[:, None]
    if has_hair:   # scalp takes the hair colour so gaps between strands do not show bare skin
        hc = np.asarray(hair_colour(hair.get("melanin", 0.85), hair.get("redness", 0.3)))
        sc = np.clip((P[:, 2] - (hairline - 0.066 * back)) / 0.006, 0, 1) * scalp
        target = np.clip(np.asarray(_lin(hc)) / np.asarray(_lin(skin_tone)), 0, 1)   # base colour x tint = hair colour
        tint = tint * (1 - sc[:, None]) + target * sc[:, None]
    rough = 0.48 - 0.12 * g((0, -0.1, 0.03), (0.03, 0.03, 0.05)) - 0.1 * g((0, -0.115, -0.045), (0.015, 0.02, 0.014)) \
        - 0.15 * lips
    ca = me.color_attributes.new("skin_tint", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.c_[np.clip(tint, 0, 1), np.ones(len(P))].reshape(-1).astype(np.float32))
    ra = me.attributes.new("skin_rough", "FLOAT", "POINT")
    ra.data.foreach_set("value", rough.astype(np.float32))
    skin_m = _skin_material(name + "_skin", tone=skin_tone, age=f["age"])
    me.materials.append(skin_m)

    for s in (-1, 1):
        ear = _ear(name, s, f["width"], skin_m)
        ear.parent = root
        objs.append(ear)

    # eyes: sclera with a front opening, iris disc in the opening, clear cornea dome over it
    sclera = _simple(name + "_sclera", (0.82, 0.77, 0.73), rough=0.25)
    iris_m = _iris_material(name + "_iris", eye_color)
    cornea = _simple(name + "_cornea", (1, 1, 1), rough=0.02, transmission=1.0, ior=1.376)
    rot = Matrix.Rotation(math.radians(90), 3, "X")
    for s in (-1, 1):
        c = (s * EYE_X, EYE_Y, 0.0)
        side = "L" if s > 0 else "R"
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=EYE_R)
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=rot)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y < -0.86 * EYE_R], context="VERTS")
        e = bpy.data.meshes.new(f"{name}_eyeball")
        bm.to_mesh(e)
        bm.free()
        for poly in e.polygons:
            poly.use_smooth = True
        eye = bpy.data.objects.new(f"{name}_eye_{side}", e)
        bpy.context.collection.objects.link(eye)
        eye.location = c
        eye.parent = root
        e.materials.append(sclera)
        objs.append(eye)
        r_iris = EYE_R * math.sqrt(1 - 0.84 ** 2)
        bm = bmesh.new()
        bmesh.ops.create_circle(bm, cap_ends=True, segments=40, radius=r_iris)
        e = bpy.data.meshes.new(f"{name}_iris")
        bm.to_mesh(e)
        bm.free()
        ir = bpy.data.objects.new(f"{name}_iris_{side}", e)
        bpy.context.collection.objects.link(ir)
        ir.location = (c[0], c[1] - 0.84 * EYE_R, c[2])
        ir.rotation_euler = (math.radians(90), 0, 0)
        ir.parent = root
        e.materials.append(iris_m)
        objs.append(ir)
        rc, apex = 0.0078, EYE_R + 0.0012
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=rc)
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=rot)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y > -(rc - (apex - 0.84 * EYE_R))], context="VERTS")
        e = bpy.data.meshes.new(f"{name}_cornea")
        bm.to_mesh(e)
        bm.free()
        for poly in e.polygons:
            poly.use_smooth = True
        co = bpy.data.objects.new(f"{name}_cornea_{side}", e)
        bpy.context.collection.objects.link(co)
        co.location = (c[0], c[1] - apex + rc, c[2])
        co.parent = root
        e.materials.append(cornea)
        objs.append(co)

    if brows:
        bmat = _hair_material(name + "_brow", melanin=0.9 if not hair else min(1.0, hair.get("melanin", 0.85) + 0.05),
                              redness=0.25, rough=0.4)
        roots, dirs = [], []
        for s in (-1, 1):
            t = rng.uniform(-1, 1, 1400)                         # -1 inner end .. +1 outer end
            x = s * (EYE_X + 0.019 * t)
            z = 0.0155 + 0.0035 * (1 - t ** 2) + rng.normal(0, 0.0011, 1400) * (1.1 - 0.5 * t)
            near = np.nonzero((P[:, 1] < -0.05) & (np.abs(P[:, 2] - 0.017) < 0.012))[0]
            Q = P[near]
            idx = near[np.argmin((Q[None, :, 0] - x[:, None]) ** 2 + (Q[None, :, 2] - z[:, None]) ** 2, axis=1)]
            roots.append(P[idx])
            lat = np.c_[np.full(1400, s * 1.0), np.zeros(1400), 0.25 + 0.3 * (t < -0.6)]
            dirs.append(0.7 * lat + 0.35 * nrm[idx])
        idx_all = np.vstack(roots)
        hb = hair_object(f"{name}_eyebrows", idx_all, np.vstack(dirs), rng.uniform(0.005, 0.009, len(idx_all)),
                         n_seg=3, radius=0.0001, curl=0.05, seed=seed, material=bmat)
        hb.parent = root
        objs.append(hb)

    if has_hair:
        hm = _hair_material(name + "_hair", melanin=hair.get("melanin", 0.85), redness=hair.get("redness", 0.3))
        cand = np.nonzero(scalp)[0]
        edge = np.clip((P[cand, 2] - (hairline[cand] - 0.066 * back[cand])) / 0.02, 0.08, 1.0) ** 1.5   # sparser at the hairline
        n = int(len(cand) * 6 * hair.get("density", 1.0))
        pick = rng.choice(cand, n, p=edge / edge.sum())
        roots = P[pick] + rng.normal(0, 0.0012, (n, 3))
        nn = nrm[pick]
        style = hair.get("style", "crop")
        L = hair.get("length", 0.022 if style == "crop" else 0.3)
        if style == "crop":      # short, combed back and down along the scalp
            comb = np.c_[0.15 * np.sign(roots[:, 0]), np.full(n, 0.6), np.full(n, -0.3)]
            ho = hair_object(f"{name}_hair", roots, 0.4 * nn + comb, rng.uniform(0.6, 1.0, n) * L, n_seg=4,
                             radius=0.0001, gravity=0.05, curl=0.12, seed=seed + 1, material=hm, follow=nn, lift=0.001)
        else:                    # long, parted in the middle, falling with gravity
            side = np.sign(roots[:, 0] + 1e-6)
            ho = hair_object(f"{name}_hair", roots, 0.5 * nn + np.c_[0.4 * side, np.full(n, 0.25), np.full(n, 0.1)],
                             rng.uniform(0.75, 1.0, n) * L, n_seg=14, radius=0.00008, gravity=0.18, curl=0.03,
                             seed=seed + 1, material=hm, follow=nn, lift=0.0012)
        ho.parent = root
        objs.append(ho)
    return {"root": root, "objects": objs, "skin": skin, "face": f}

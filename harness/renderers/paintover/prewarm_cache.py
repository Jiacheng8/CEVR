"""Fill the OptiX kernel cache used by the paint-over renderer (a trusted render, run OUTSIDE the sandbox).

OptiX compiles its GPU modules on first use: about 5 s for the plain path tracer and about 70 s for the
shader ray-tracing variant (Ambient Occlusion / Bevel shader nodes, used by photokit.mat()), separately for
scenes with and without hair curves (the primitive types are compiled into each module). Sandboxed renders
get a private copy of this cache (renderers.paintover.kernel_cache), so they never compile. Re-run after a
Blender or NVIDIA driver update:

  C=cache/blender        # = renderers.paintover.kernel_cache (relative to harness/)
  CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH=$C/nv XDG_CACHE_HOME=$C/xdg OPTIX_CACHE_PATH=$C/optix \
    $BLENDER -b --factory-startup --python renderers/paintover/prewarm_cache.py
"""
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photokit as pk  # noqa: E402



def build(raytrace: bool, hair: bool):
    """A small scene with the given kernel features (OptiX bakes the primitive types into each module)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = 64
    sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    sc.render.use_motion_blur = False
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    pk.AO_DIRT = raytrace
    pk.sky("sunny", clouds=0.3)
    pk.ground("concrete")
    pk.box("b", 1, (0, 0, 0.5), mat=pk.mat("m", "#884422", "paint"))
    if raytrace:                                        # Bevel node as well as the AO node from mat()
        m2 = bpy.data.materials.new("bevel")
        m2.use_nodes = True
        bev = m2.node_tree.nodes.new("ShaderNodeBevel")
        m2.node_tree.links.new(bev.outputs[0], m2.node_tree.nodes["Principled BSDF"].inputs["Normal"])
        pk.sphere("s", 0.4, (1.2, 0, 0.4), mat=m2)
    pk.sphere("glass", 0.3, (-1.2, 0, 0.3), mat=pk.mat("g", "#ffffff", "glass"))
    pk.sphere("skin", 0.3, (0, 1.2, 0.3), mat=pk.mat("sk", "#c89070", "skin"))
    if hair:
        lawn = pk.plane("lawn", 3, (0, 0, 0.01))
        pk.hair(lawn, 0.05, 2000, children=2)
    vol = pk.box("fog", 1, (0, -1.5, 0.5), bevel=0)
    vm = bpy.data.materials.new("vol")
    vm.use_nodes = True
    nt = vm.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    vol.data.materials.append(vm)
    pk.text("t", "TEXT", 0.2, (0, -1, 1))
    pk.point_light("p", (1, -1, 2), 100)
    pk.area_light("a", (-1, -2, 2), (0, 0, 0))
    pk.spot_light("sp", (2, 2, 3), (0, 0, 0))
    pk.camera((0, -5, 2), (0, 0, 0.5))


for raytrace in (True, False):
    for hair in (True, False):
        build(raytrace, hair)
        t = time.time()
        bpy.ops.render.render()
        print(f"PREWARM shader_raytrace={raytrace} hair={hair}: {time.time() - t:.1f} s")

import bpy, math
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
g = bpy.context.object; g.name = "ground"
m = bpy.data.materials.new("ground"); m.use_nodes = True
m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.35, 0.25, 1)
g.data.materials.append(m)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1)); b = bpy.context.object; b.name = "ball"
bpy.ops.object.shade_smooth()
mb = bpy.data.materials.new("ball"); mb.use_nodes = True
mb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.05, 0.05, 1)
b.data.materials.append(mb)
bpy.ops.mesh.primitive_cube_add(size=1, location=(2.2, 0.8, 0.5)); bpy.context.object.name = "box"
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), 0, math.radians(30))); bpy.context.object.data.energy = 3
w = bpy.data.worlds.new("w"); bpy.context.scene.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.5, 0.6, 0.8, 1)
bpy.ops.object.camera_add(location=(0, -7, 2.2), rotation=(math.radians(82), 0, 0))
bpy.context.scene.camera = bpy.context.object
print("scene built")

```python
import bpy, bmesh, json, math
from pathlib import Path

bpy.ops.wm.read_factory_settings(use_empty=True)

NAME = 'timber_shelving_clutter'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def mat(name, color, rough, metal=0.0, emit=None, emit_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if emit is not None:
        b.inputs['Emission Color'].default_value = (*emit, 1.0)
        b.inputs['Emission Strength'].default_value = emit_str
    return m

M_OAK = mat('Oak', (0.28, 0.16, 0.08), 0.72)
M_CERAMIC = mat('Ceramic', (0.78, 0.72, 0.62), 0.28)
M_GLASS = mat('Glass', (0.55, 0.72, 0.68), 0.08)
M_LEATHER = mat('Leather', (0.32, 0.10, 0.06), 0.55)
M_BRASS = mat('Brass', (0.72, 0.55, 0.22), 0.25, 0.95)
M_ROPE = mat('Rope', (0.62, 0.50, 0.30), 0.85)
M_WAX = mat('Wax', (0.92, 0.88, 0.78), 0.45)
M_FLAME = mat('Flame', (1.0, 0.6, 0.15), 0.3, emit=(1.0, 0.55, 0.1), emit_str=8.0)

def new_obj(name, bm, material):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

def box(name, sx, sy, sz, loc, material, bevel=0.004, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts[:])
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES')
    ob = new_obj(name, bm, material)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def cyl(name, r, h, loc, material, segs=16, rot=(0, 0, 0), bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=h)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES')
    ob = new_obj(name, bm, material)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def sphere(name, r, loc, material, segs=16, rings=10, scale=(1, 1, 1)):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=r)
    bmesh.ops.scale(bm, vec=scale, verts=bm.verts[:])
    ob = new_obj(name, bm, material)
    ob.location = loc
    return ob

def torus(name, major, minor, loc, material, rot=(0, 0, 0), mseg=16, nseg=8):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=mseg, minor_segments=nseg, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(material)
    return o

def bracket(name, loc, material):
    bm = bmesh.new()
    w, h, t = 0.16, 0.12, 0.03
    vs = [bm.verts.new((-t/2, 0, 0)), bm.verts.new((-t/2, w, 0)), bm.verts.new((-t/2, 0, -h)),
          bm.verts.new((t/2, 0, 0)), bm.verts.new((t/2, w, 0)), bm.verts.new((t/2, 0, -h))]
    for f in [(0,1,2),(3,4,5),(0,3,5,2),(0,1,4,3),(1,2,5,4)]:
        bm.faces.new([vs[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.004, segments=2, affect='EDGES')
    ob = new_obj(name, bm, material)
    ob.location = loc
    return ob

# --- Shelf unit ---
box('backboard', 1.6, 0.03, 0.9, (0, 0, 0.45), M_OAK, bevel=0.006)
box('top_trim', 1.64, 0.06, 0.04, (0, 0.02, 0.92), M_OAK, bevel=0.005)

shelf_z = [0.15, 0.45, 0.75]
for i, z in enumerate(shelf_z):
    box(f'shelf_{i}', 1.6, 0.22, 0.035, (0, 0.11, z), M_OAK, bevel=0.005)
    for sx in (-0.6, 0.6):
        bracket(f'bracket_{i}_{sx}', (sx, 0.015, z - 0.0175), M_OAK)

# --- Books on shelf 0 ---
for i in range(4):
    h = 0.20 + 0.02 * (i % 2)
    box(f'book_{i}', 0.045, 0.16, h, (-0.65 + i * 0.05, 0.11, 0.1675 + h / 2), M_LEATHER, bevel=0.004)

# --- Jugs ---
def jug(name, loc, s=1.0):
    x, y, z = loc
    sphere(name + '_body', 0.09 * s, (x, y, z + 0.09 * s), M_CER
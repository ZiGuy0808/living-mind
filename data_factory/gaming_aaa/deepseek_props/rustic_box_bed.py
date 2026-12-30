import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector, Matrix

bpy.ops.wm.read_factory_settings(use_empty=True)

NAME = 'rustic_box_bed'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def mkmat(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m

M_OAK  = mkmat('Oak_Dark',   (0.13, 0.075, 0.035), 0.72)
M_WOOD = mkmat('Wood_Light', (0.30, 0.19, 0.09),   0.66)
M_STRAW= mkmat('Straw',      (0.70, 0.58, 0.26),   0.90)
M_LINEN= mkmat('Linen',      (0.86, 0.83, 0.73),   0.92)
M_WOOL = mkmat('Wool',       (0.34, 0.11, 0.09),   0.96)
M_IRON = mkmat('Iron',       (0.11, 0.11, 0.12),   0.42, 0.9)

def add_obj(name, bm, material):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

def box(name, size, loc, material, bevel=0.008, seg=2, rot=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=seg,
                        affect='EDGES', profile=0.5, clamp_overlap=True)
    if rot is not None:
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=rot, verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return add_obj(name, bm, material)

# ---- Corner posts ----
for i, (px, py) in enumerate([(-0.96, -0.56), (-0.96, 0.56), (0.96, -0.56), (0.96, 0.56)]):
    box(f'Post_{i}',     (0.13, 0.13, 1.90), (px, py, 0.95), M_OAK,  bevel=0.012, seg=2)
    box(f'PostCap_{i}',  (0.16, 0.16, 0.05), (px, py, 1.92), M_WOOD, bevel=0.008, seg=2)
    box(f'PostBase_{i}', (0.17, 0.17, 0.07), (px, py, 0.035), M_IRON, bevel=0.006, seg=1)

# ---- Headboard ----
HX = -0.96
box('HB_BottomRail', (0.07, 1.00, 0.10), (HX, 0, 0.40), M_OAK,  bevel=0.008)
box('HB_TopRail',    (0.07, 1.00, 0.12), (HX, 0, 1.42), M_OAK,  bevel=0.008)
box('HB_Panel',      (0.04, 0.82, 0.95), (HX, 0, 0.92), M_WOOD, bevel=0.006)
for s in (-1, 1):
    box(f'HB_Stile_{s}', (0.06, 0.10, 1.00), (HX, s * 0.45, 0.92), M_OAK, bevel=0.008)

# ---- Carved top rail ----
box('HB_CarvedRail', (0.12, 1.15, 0.10), (HX, 0, 1.53), M_OAK, bevel=0.012)
for k in range(5):
    yy = -0.40 + k * 0.20
    box(f'HB_Carve_{k}', (0.10, 0.10, 0.06), (HX, yy, 1.61), M_WOOD, bevel=0.010)

# ---- Footboard ----
FX = 0.96
box('FB_BottomRail', (0.07, 1.00, 0.10), (FX, 0, 0.40), M_OAK,  bevel=0.008)
box('FB_TopRail',    (0.07, 1.00, 0.12), (FX, 0, 1.10), M_OAK,  bevel=0.008)
box('FB_Panel',      (0.04, 0.82, 0.62), (FX, 0, 0.76), M_WOOD, bevel=0.006)
for s in (-1, 1):
    box(f'FB_Stile_{s}', (0.06, 0.10, 0.68), (FX, s * 0.45, 0.76), M_OAK, bevel=0.008)

# ---- Side rails ----
for s in (-1, 1):
    box(f'SideRail_{s}', (1.80, 0.08, 0.10), (0, s * 0.56, 0.42), M_OAK, bevel=0.008)

# ---- Woven slat base ----
for k in range(14):
    xx = -0.85 + k * (1.70 / 13.0)
    box(f'Slat_{k}', (0.07, 1.05, 0.03), (xx, 0, 0.44), M_WOOD, bevel=0.005, seg=1)

# ---- Straw mattress ----
box('Mattress', (1.75, 1.05, 0.20), (0, 0, 0.56), M_STRAW, bevel=0.05, seg=3)
for k in range(6):
    xx = -0.70 + k * 0.28
    box(f'StrawTuft_{k}', (0.10, 0.90, 0.04), (xx, 0, 0.665), M_STRAW, bevel=0.02, seg=2)

# ---- Linen pillow ----
box('Pillow', (0.55, 0.80, 0.16), (-0.55, 0, 0.74), M_LINEN, bevel=0.06, seg=3)

# ---- Folded wool blanket ----
box('Blanket_Lower', (0.75, 1.05, 0.10), (0.45, 0, 0.71), M_WOOL, bevel=0.03, seg=2)
box('Blanket_Upper', (0.70, 1.00, 0.08), (0.45, 0, 0.80), M_WOOL, bevel=0.03, seg=2)

# ---- Telemetry & export ----
total_tris = 0
mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        mesh_cnt += 1
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)

bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB', export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False, apply_unit_scale=True)

print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": total_tris >= 600}))
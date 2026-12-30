import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector, Matrix

NAME = 'hearth_cauldron_set'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

def mat(name, color, rough, metal, emis=None, estr=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if emis is not None:
        b.inputs['Emission Color'].default_value = (*emis, 1.0)
        b.inputs['Emission Strength'].default_value = estr
    return m

M_STONE = mat('Stone', (0.34, 0.31, 0.28), 0.86, 0.0)
M_STONE_D = mat('StoneDark', (0.15, 0.14, 0.13), 0.92, 0.0)
M_IRON = mat('Iron', (0.10, 0.10, 0.11), 0.42, 0.92)
M_CAST = mat('CastIron', (0.045, 0.045, 0.05), 0.62, 0.85)
M_WOOD = mat('Wood', (0.21, 0.12, 0.06), 0.82, 0.0)
M_EMBER = mat('Ember', (0.85, 0.22, 0.03), 0.55, 0.0, (1.0, 0.30, 0.06), 7.0)
M_ASH = mat('Ash', (0.11, 0.10, 0.09), 0.96, 0.0)

def new_obj(name, bm, material):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

def _rot(bm, loc, rot):
    if any(rot):
        m = Matrix.Rotation(rot[0], 3, 'X') @ Matrix.Rotation(rot[1], 3, 'Y') @ Matrix.Rotation(rot[2], 3, 'Z')
        bmesh.ops.rotate(bm, cent=Vector(loc), matrix=m, verts=bm.verts)

def box(name, size, loc, material, bevel=0.02, segs=2, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=segs, affect='EDGES', profile=0.5)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    _rot(bm, loc, rot)
    return new_obj(name, bm, material)

def cyl(name, r1, r2, depth, loc, material, segs=16, rot=(0, 0, 0), bevel=0.008):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect='EDGES', profile=0.5)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    _rot(bm, loc, rot)
    return new_obj(name, bm, material)

def lathe(name, profile, loc, material, segs=24):
    bm = bmesh.new()
    rings = []
    for (r, z) in profile:
        ring = [bm.verts.new((r * math.cos(2 * math.pi * i / segs), r * math.sin(2 * math.pi * i / segs), z)) for i in range(segs)]
        rings.append(ring)
    for j in range(len(rings) - 1):
        for i in range(segs):
            bm.faces.new((rings[j][i], rings[j][(i + 1) % segs], rings[j + 1][(i + 1) % segs], rings[j + 1][i]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return new_obj(name, bm, material)

# ---------------- Hearth stone structure ----------------
box('HearthFloor', (2.40, 1.20, 0.12), (0, 0.0, 0.06), M_STONE_D, bevel=0.025)
box('BackWall', (2.40, 0.25, 1.90), (0, 0.55, 0.95), M_STONE, bevel=0.03)
box('PillarL', (0.35, 0.90, 1.70), (-0.95, 0.05, 0.85), M_STONE, bevel=0.03)
box('PillarR', (0.35, 0.90, 1.70), (0.95, 0.05, 0.85), M_STONE, bevel=0.03)
box('Lintel', (2.40, 0.90, 0.25), (0, 0.05, 1.825), M_STONE, bevel=0.03)
box('Mantel', (2.70, 1.05, 0.12), (0, 0.05, 2.01), M_STONE_D, bevel=0.025)
for sx in (-0.95, 0.95):
    for k, z in enumerate((0.36, 0.86, 1.36)):
        box(f'Block_{sx}_{k}', (0.39, 0.94, 0.42), (sx, 0.05, z), M_STONE, bevel=0.02)

# ---------------- Ash + ember bed ----------------
cyl('AshBed', 0.55, 0.55, 0.035, (0, 0.10, 0.138), M_ASH, segs=24, bevel=0.01)
cyl('EmberBed', 0.44, 0.42, 0.055, (0, 0.10, 0.165), M_EMBER, segs=20, bevel=0.012)
for i, (ex, ey, er) in enumerate(((-0.22, 0.02, 0.09), (0.18, 0.20, 0.08), (0.05, -0.10, 0.07), (-0.10, 0.28, 0.06))):
    cyl(f'Ember_{i}', er, er * 0.8, 0.05, (ex, ey, 0.20), M_EMBER, segs=10, bevel=0.01)

# ---------------- Andirons ----------------
for sx in (-0.46, 0.46):
    cyl(f'AndironPost_{sx}', 0.028, 0.024, 0.52, (sx, -0.16, 0.38), M_IRON, segs=12)
    cyl(f'AndironBar_{sx}', 0.024, 0.024, 0.58, (sx, 0.06, 0.22), M_IRON, segs=12, rot=(math.pi / 2, 0, 0))
    cyl(f'AndironFoot_{sx}', 0.05, 0.035, 0.05, (sx, -0.16, 0.145), M_IRON, segs=12)
    cyl(f'AndironFinial_{sx}', 0.045, 0.012, 0.09, (sx, -0.16, 0.68), M_IRON, segs=12)

# ---------------- Stacked firewood ----------------
logs = [
    (0.00, 0.02, 0.225, 0.78, 0.070, 0.00),
    (0.02, 0.175, 0.225, 0.74, 0.068, 0.05),
    (-0.03, 0.095, 0.345, 0.70, 0.066, -0.04),
    (0.04, 0.095, 0.460, 0.62, 0.062, 0.03),
    (-0.02, 0.02, 0.345, 0.55, 0.058, 0.10),
]
for i, (lx, ly, lz, ln, lr, lrot) in enumerate(logs):
    cyl(f'Log_{i}', lr, lr * 0.94, ln, (lx, ly, lz), M_WOOD, segs=14, rot=(0, math.pi / 2, lrot), bevel=0.012)

# ---------------- Hanging iron crane ----------------
cyl('CranePost', 0.036, 0.032, 1.46, (0.72, -0.35, 0.85), M_IRON, segs=14)
cyl('CraneBase', 0.075, 0.055, 0.06, (0.72, -0.35, 0.155), M_IRON, segs=14)
cyl('CraneArm', 0.030, 0.026, 0.82, (0.34, -0.35, 1.50), M_IRON, segs=14, rot=(0, math.pi / 2, 0))
cyl('CraneBrace', 0.020, 0.018, 0.42, (0.60, -0.35, 1.32), M_IRON, segs=10, rot=(0, math.radians(52), 0))
cyl('CraneChain', 0.012, 0.012, 0.34, (0.05, -0.35, 1.35), M_IRON, segs=8, bevel=0.004)
cyl('CraneHook', 0.030, 0.014, 0.05, (0.05, -0.35, 1.19), M_IRON, segs=10)

# ---------------- Cast-iron cauldron ----------------
profile = [
    (0.000, 0.000), (0.090, 0.005), (0.170, 0.040), (0.230, 0.110),
    (0.265, 0.210), (0.275, 0.300), (0.285, 0.360), (0.300, 0.400),
    (0.275, 0.400), (0.255, 0.340), (0.245, 0.240), (0.210, 0.130),
    (0.130, 0.060), (0.000, 0.045),
]
lathe('Cauldron', profile, (0.05, -0.35, 0.78), M_CAST, segs=24)
cyl('CauldronRim', 0.305, 0.305, 0.022, (0.05, -0.35, 1.185), M_CAST, segs=24, bevel=0.006)
cyl('CauldronLug', 0.045, 0.030, 0.035, (0.05, -0.35, 1.205), M_CAST, segs=12)

# ---------------- Export ----------------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB', export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False, apply_unit_scale=True)

total_tris = 0
mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        mesh_cnt += 1
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)

print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": total_tris >= 600}))
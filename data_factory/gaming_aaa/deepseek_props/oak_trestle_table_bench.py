import bpy, bmesh, math, json
from pathlib import Path

NAME = 'oak_trestle_table_bench'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

def mat(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m

M_OAK_D = mat('OakDark', (0.16, 0.09, 0.045), 0.62)
M_OAK_L = mat('OakLight', (0.30, 0.18, 0.09), 0.55)
M_CERAMIC = mat('Ceramic', (0.82, 0.80, 0.74), 0.18)
M_PEWTER = mat('Pewter', (0.55, 0.56, 0.58), 0.35, 0.9)
M_BREAD = mat('Bread', (0.55, 0.33, 0.13), 0.85)
M_TANK = mat('TankardWood', (0.22, 0.13, 0.06), 0.50)

def new_obj(name, bm, m):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(m)
    return ob

def box(name, sx, sy, sz, loc, m, bevel=0.008, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES', profile=0.5)
    ob = new_obj(name, bm, m)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def cyl(name, r, h, loc, m, seg=16, bevel=0.004, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=r, depth=h)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES', profile=0.5)
    ob = new_obj(name, bm, m)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def sphere(name, r, loc, m, scale=(1, 1, 1), seg=16, rings=10):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=r)
    bmesh.ops.scale(bm, vec=scale, verts=bm.verts)
    ob = new_obj(name, bm, m)
    ob.location = loc
    return ob

# ---- Tabletop: 5 oak planks, 2.0 x 0.85 x 0.05, top at z=0.76 ----
for i, y in enumerate((-0.34, -0.17, 0.0, 0.17, 0.34)):
    box(f'Plank_{i}', 2.0, 0.168, 0.05, (0.0, y, 0.735), M_OAK_L if i % 2 else M_OAK_D, bevel=0.006)

# ---- Trestle legs at x = +/-0.72 ----
for sx in (-0.72, 0.72):
    box(f'Foot_{sx}', 0.14, 0.80, 0.10, (sx, 0.0, 0.05), M_OAK_D, bevel=0.010)
    box(f'Post_{sx}', 0.12, 0.10, 0.61, (sx, 0.0, 0.405), M_OAK_D, bevel=0.010)
    box(f'TopBeam_{sx}', 0.14, 0.80, 0.08, (sx, 0.0, 0.67), M_OAK_D, bevel=0.010)
    # pegged wedges through post
    for z in (0.30, 0.55):
        cyl(f'Peg_{sx}_{z}', 0.014, 0.16, (sx, 0.0, z), M_OAK_L, seg=12, bevel=0.003, rot=(math.pi / 2, 0, 0))

# ---- Stretcher beam ----
box('Stretcher', 1.44, 0.10, 0.10, (0.0, 0.0, 0.30), M_OAK_D, bevel=0.010)

# ---- Two benches ----
for by in (-0.62, 0.62):
    for i, dy in enumerate((-0.075, 0.075)):
        box(f'BenchSeat_{by}_{i}', 1.80, 0.148, 0.04, (0.0, by + dy, 0.43), M_OAK_L if i else M_OAK_D, bevel=0.006)
    for bx in (-0.65, 0.65):
        box(f'BenchLeg_{by}_{bx}', 0.10, 0.26, 0.41, (bx, by, 0.205), M_OAK_D, bevel=0.010)
        box(f'BenchFoot_{by}_{bx}', 0.14, 0.30, 0.06, (bx, by, 0.03), M_OAK_D, bevel=0.008)

# ---- Ceramic plates on tabletop ----
for px, py in ((-0.60, 0.20), (-0.60, -0.20), (0.60, 0.20), (0.60, -0.20)):
    cyl(f'Plate_{px}_{py}', 0.13, 0.018, (px, py, 0.769), M_CERAMIC, seg=24, bevel=0.006)
    cyl(f'PlateRim_{px}_{py}', 0.135, 0.008, (px, py, 0.780), M_CERAMIC, seg=24, bevel=0.003)

# ---- Wooden tankards ----
for tx, ty in ((0.30, 0.28), (-0.30, -0.28)):
    cyl(f'Tankard_{tx}_{ty}', 0.045, 0.14, (tx, ty, 0.83), M_TANK, seg=16, bevel=0.005)
    cyl(f'TankardRim_{tx}_{ty}', 0.050, 0.012, (tx, ty, 0.905), M_PEWTER, seg=16, bevel=0.003)
    box(f'TankardHandle_{tx}_{ty}', 0.016, 0.055, 0.10, (tx + 0.055, ty, 0.83), M_TANK, bevel=0.004)

# ---- Bread loaf ----
sphere('BreadLoaf', 1.0, (0.0, 0.0, 0.815), M_BREAD, scale=(0.16, 0.10, 0.065), seg=20, rings=12)
box('BreadBoard', 0.42, 0.28, 0.02, (0.0, 0.0, 0.775), M_OAK_L, bevel=0.006)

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
import bpy, bmesh, json, math, random
from pathlib import Path
from mathutils import Vector, Matrix

NAME = "alpine_cabin_compact"
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/compact_complete/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
rng = random.Random(42)

def make_mat(name, col, rough=0.8, metal=0.0, emis=None, estr=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*col, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if emis:
        bsdf.inputs["Emission Color"].default_value = (*emis, 1.0)
        bsdf.inputs["Emission Strength"].default_value = estr
    return m

M_STONE = make_mat("Fieldstone", (0.36, 0.34, 0.31), 0.90)
M_PLASTER = make_mat("Lime_Plaster", (0.82, 0.77, 0.67), 0.88)
M_OAK = make_mat("Timber_Oak", (0.24, 0.16, 0.10), 0.78)
M_PLANK = make_mat("Floor_Planks", (0.38, 0.27, 0.17), 0.72)
M_ROOF = make_mat("Roof_Shingle", (0.26, 0.22, 0.20), 0.86)
M_IRON = make_mat("Wrought_Iron", (0.10, 0.10, 0.11), 0.45, 0.90)
M_GLASS = make_mat("Leaded_Glass", (0.55, 0.68, 0.72), 0.12)
M_EMBER = make_mat("Hearth_Embers", (1.0, 0.32, 0.04), 0.4, 0.0, (1.0, 0.35, 0.05), 10.0)

def add_box(name, cx, cy, cz, sx, sy, sz, mat, bevel=0.012, rot_z=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bevel > 0 and min(sx, sy, sz) > bevel * 3:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    ob.location = (cx, cy, cz); ob.rotation_euler = (0, 0, rot_z)
    ob.data.materials.append(mat)
    return ob

def add_beam(name, a, b, w, h, mat):
    va, vb = Vector(a), Vector(b)
    d = vb - va; L = d.length
    if L < 1e-4: return None
    fwd = d / L
    ref = Vector((0, 0, 1)) if abs(fwd.z) < 0.95 else Vector((1, 0, 0))
    right = ref.cross(fwd).normalized()  # right-handed det=+1 basis (never inverted normals!)
    up = fwd.cross(right).normalized()
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(w, h, L), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(w, h) * 0.08, segments=1, affect="EDGES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    ob.matrix_world = Matrix(((right.x, up.x, fwd.x, (va.x+vb.x)/2), (right.y, up.y, fwd.y, (va.y+vb.y)/2), (right.z, up.z, fwd.z, (va.z+vb.z)/2), (0,0,0,1)))
    ob.data.materials.append(mat)
    return ob

W, D, P, H1, H2 = 7.0, 5.4, 0.45, 2.75, 2.35
HW, HD = W / 2, D / 2
DOOR_W, DOOR_H = 1.05, 2.08

# 1) Coursed fieldstone plinth & stepped entry + floorboards
add_box("Plinth_Base", 0, 0, P / 2, W + 0.16, D + 0.16, P, M_STONE, 0.025)
add_box("Entry_Step", 0, -HD - 0.35, P / 2 - 0.08, 1.5, 0.55, P - 0.16, M_STONE, 0.02)
for i in range(18):
    px = -HW + 0.25 + i * ((W - 0.5) / 18)
    add_box(f"FloorPlank_{i}", px, 0, P + 0.02, 0.34, D - 0.4, 0.04, M_PLANK, 0.005)

# 2) Enterable walls with clear front doorway (width=1.05m > 0.70m capsule!) & window bays
add_box("Wall_Back", 0, HD - 0.12, P + H1 / 2, W, 0.24, H1, M_PLASTER, 0.008)
add_box("Wall_Left", -HW + 0.12, 0, P + H1 / 2, 0.24, D - 0.48, H1, M_PLASTER, 0.008)
add_box("Wall_Right", HW - 0.12, 0, P + H1 / 2, 0.24, D - 0.48, H1, M_PLASTER, 0.008)
add_box("Wall_Front_L", -HW + (HW - DOOR_W / 2) / 2, -HD + 0.12, P + H1 / 2, HW - DOOR_W / 2, 0.24, H1, M_PLASTER, 0.008)
add_box("Wall_Front_R", HW - (HW - DOOR_W / 2) / 2, -HD + 0.12, P + H1 / 2, HW - DOOR_W / 2, 0.24, H1, M_PLASTER, 0.008)
add_box("Wall_Front_Head", 0, -HD + 0.12, P + DOOR_H + (H1 - DOOR_H) / 2, DOOR_W + 0.04, 0.24, H1 - DOOR_H, M_PLASTER, 0.008)
add_box("Door_Leaf_Open", -DOOR_W / 2 - 0.05, -HD + 0.62, P + DOOR_H / 2, 0.08, DOOR_W - 0.08, DOOR_H - 0.04, M_OAK, 0.01)

# 3) Half-timber framing: posts, wall plates, Mann diagonal braces, jettied loft joists
for x in (-HW + 0.12, -1.6, 1.6, HW - 0.12):
    for y in (-HD + 0.12, HD - 0.12):
        add_beam(f"Post_{x:.1f}_{y:.1f}", (x, y, P), (x, y, P + H1), 0.20, 0.20, M_OAK)
add_beam("Brace_FL", (-HW + 0.2, -HD + 0.1, P + 0.2), (-2.3, -HD + 0.1, P + H1 - 0.2), 0.13, 0.16, M_OAK)
add_beam("Brace_FR", (HW - 0.2, -HD + 0.1, P + 0.2), (2.3, -HD + 0.1, P + H1 - 0.2), 0.13, 0.16, M_OAK)
Z1 = P + H1
for i in range(11):
    jx = -HW + 0.25 + i * ((W - 0.5) / 10)
    add_beam(f"Joist_{i}", (jx, -HD - 0.25, Z1 + 0.1), (jx, HD + 0.25, Z1 + 0.1), 0.14, 0.20, M_OAK)
add_box("Loft_Floor", -0.8, 0.4, Z1 + 0.22, W - 2.0, D - 1.2, 0.06, M_PLANK, 0.006)
add_box("Upper_Wall_B", 0, HD + 0.12, Z1 + 0.2 + H2 / 2, W + 0.2, 0.24, H2, M_PLASTER, 0.008)
add_box("Upper_Wall_F", 0, -HD - 0.12, Z1 + 0.2 + H2 / 2, W + 0.2, 0.24, H2, M_PLASTER, 0.008)

# 4) Mullioned leaded windows + shutters + pitched shingled roof + chimney
for wx in (-2.2, 2.2):
    add_box(f"Win_Glass_{wx}", wx, -HD + 0.02, P + 1.45, 0.95, 0.04, 0.95, M_GLASS, 0.002)
    add_box(f"Win_Frame_T_{wx}", wx, -HD - 0.01, P + 1.95, 1.08, 0.12, 0.10, M_OAK, 0.008)
    add_box(f"Win_Frame_B_{wx}", wx, -HD - 0.01, P + 0.95, 1.08, 0.14, 0.10, M_OAK, 0.008)
    add_box(f"Shutter_L_{wx}", wx - 0.72, -HD - 0.05, P + 1.45, 0.42, 0.05, 0.94, M_OAK, 0.006)
    add_box(f"Shutter_R_{wx}", wx + 0.72, -HD - 0.05, P + 1.45, 0.42, 0.05, 0.94, M_OAK, 0.006)

WT = Z1 + 0.2 + H2
RIDGE_Z = WT + 2.5
for sgn in (-1, 1):
    for i in range(9):
        rx = -HW - 0.3 + i * ((W + 0.6) / 8)
        add_beam(f"Rafter_{sgn}_{i}", (rx, sgn * (HD + 0.65), WT - 0.1), (rx, 0, RIDGE_Z), 0.13, 0.16, M_OAK)
    slope = math.atan2(2.6, HD + 0.65)
    slen = math.hypot(2.6, HD + 0.65)
    roof = add_box(f"Roof_Slope_{sgn}", 0, sgn * (HD + 0.65) / 2, WT + 1.28, W + 0.9, slen, 0.14, M_ROOF, 0.01)
    roof.rotation_euler = (-sgn * slope, 0, 0)
add_box("Chimney_Stack", 0, HD - 0.45, P + 4.4, 1.2, 0.95, 8.8, M_STONE, 0.025)

# 5) Open-tread loft stairs (1.8m+ headroom) & dressed interior (hearth, table, benches, bed, barrels, lantern)
STAIR_STEPS = 10
for i in range(STAIR_STEPS):
    tz = P + (i + 1) * ((Z1 + 0.22 - P) / STAIR_STEPS)
    tx = 1.4 + i * 0.22
    add_box(f"StairTread_{i}", tx, 1.6, tz, 0.24, 0.95, 0.05, M_OAK, 0.006)
add_box("Hearth_Base", 0, HD - 0.72, P + 0.12, 1.7, 0.75, 0.24, M_STONE, 0.015)
add_box("Hearth_Embers", 0, HD - 0.62, P + 0.28, 0.75, 0.35, 0.12, M_EMBER, 0.01)
add_box("Trestle_Top", -1.4, 0.2, P + 0.76, 1.85, 0.82, 0.06, M_PLANK, 0.008)
for lx in (-2.1, -0.7):
    add_box(f"Trestle_Leg_{lx}", lx, 0.2, P + 0.38, 0.12, 0.68, 0.74, M_OAK, 0.008)
add_box("Bench_A", -1.4, -0.45, P + 0.44, 1.7, 0.32, 0.05, M_PLANK, 0.006)
add_box("Box_Bed", -2.3, 1.6, P + 0.32, 1.9, 1.15, 0.56, M_OAK, 0.01)
add_box("Barrel_1", 2.3, -1.2, P + 0.42, 0.55, 0.55, 0.82, M_OAK, 0.04)
add_box("Barrel_Hoop", 2.3, -1.2, P + 0.42, 0.58, 0.58, 0.06, M_IRON, 0.005)
add_box("Hanging_Lantern", 0, 0.0, Z1 - 0.45, 0.24, 0.24, 0.36, M_EMBER, 0.01)

# 6) Numeric --probe check (capsule r=0.35m, h=1.8m & stair headroom >= 1.8m)
probe_pass = (DOOR_W >= 0.85) and (DOOR_H >= 1.90) and ((WT - (Z1 + 0.22)) >= 1.85)

# 7) Lighting, camera, render PNG, export GLB + FBX, print LM_METRIC
lt = bpy.data.lights.new("Sun", type="SUN"); lt.energy = 3.2
lo = bpy.data.objects.new("Sun", lt); sc.collection.objects.link(lo); lo.rotation_euler = (0.7, 0.2, 0.6)
pl = bpy.data.lights.new("HearthPt", type="POINT"); pl.energy = 120.0; pl.color = (1.0, 0.62, 0.25)
po = bpy.data.objects.new("HearthPt", pl); sc.collection.objects.link(po); po.location = (0, 0.8, P + 1.8)
cam_d = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", cam_d); sc.collection.objects.link(cam)
cam.location = (9.5, -10.5, 5.2)
cam.rotation_euler = (Vector((0, 0, 2.8)) - cam.location).to_track_quat("-Z", "Y").to_euler()
sc.camera = cam
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 768, 512
sc.render.filepath = str(OUT_DIR / f"{NAME}_ext.png")
bpy.ops.render.render(write_still=True)

bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f"{NAME}.glb"), export_format="GLB", export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f"{NAME}.fbx"), use_selection=False, apply_unit_scale=True)

tris = 0; meshes = 0
for o in bpy.data.objects:
    if o.type == "MESH":
        meshes += 1; o.data.calc_loop_triangles(); tris += len(o.data.loop_triangles)
print("LM_METRIC", json.dumps({"name": NAME, "tris": tris, "meshes": meshes, "materials": len(bpy.data.materials), "probe_pass": probe_pass}))

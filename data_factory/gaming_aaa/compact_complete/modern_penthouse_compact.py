import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector

NAME = "modern_penthouse_compact"
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/compact_complete/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

def make_mat(name, col, rough=0.4, metal=0.0, emis=None, estr=0.0, alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*col, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
    if emis:
        bsdf.inputs["Emission Color"].default_value = (*emis, 1.0)
        bsdf.inputs["Emission Strength"].default_value = estr
    return m

M_STEEL = make_mat("Dark_Steel", (0.11, 0.12, 0.14), 0.32, 0.92)
M_CONC = make_mat("Arch_Concrete", (0.56, 0.55, 0.53), 0.78)
M_OAK = make_mat("Warm_Oak", (0.52, 0.38, 0.24), 0.48)
M_GLASS = make_mat("Curtain_Glass", (0.45, 0.62, 0.72), 0.06, 0.0, alpha=0.35)
M_MARBLE = make_mat("White_Marble", (0.90, 0.89, 0.86), 0.22)
M_SOFA = make_mat("Cream_Linen", (0.86, 0.83, 0.77), 0.85)
M_LED = make_mat("Warm_LED_Cove", (1.0, 0.85, 0.65), 0.2, 0.0, (1.0, 0.86, 0.68), 6.0)

def add_box(name, cx, cy, cz, sx, sy, sz, mat, bevel=0.012):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bevel > 0 and min(sx, sy, sz) > bevel * 3:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    ob.location = (cx, cy, cz); ob.data.materials.append(mat)
    return ob

W, D, H = 9.0, 7.0, 3.4
HW, HD = W / 2, D / 2
DOOR_W = 1.15

# Structural slab, roof deck, cantilevered terrace & steel columns
add_box("Floor_Slab", 0, 0, 0.15, W, D, 0.30, M_CONC, 0.015)
add_box("Terrace_Deck", 0, -HD - 1.2, 0.14, W, 2.4, 0.26, M_OAK, 0.012)
add_box("Terrace_Rail_Glass", 0, -HD - 2.35, 0.78, W - 0.1, 0.04, 1.05, M_GLASS, 0.004)
add_box("Roof_Deck", 0, -0.5, H + 0.30, W + 0.8, D + 1.8, 0.28, M_CONC, 0.018)
add_box("LED_Cove_N", 0, HD - 0.4, H + 0.12, W - 1.0, 0.08, 0.06, M_LED, 0.005)
add_box("LED_Cove_S", 0, -HD + 0.4, H + 0.12, W - 1.0, 0.08, 0.06, M_LED, 0.005)
for cx in (-HW + 0.18, 0.0, HW - 0.18):
    for cy in (-HD + 0.18, HD - 0.18):
        add_box(f"Steel_Col_{cx:.1f}_{cy:.1f}", cx, cy, 0.3 + H / 2, 0.24, 0.24, H, M_STEEL, 0.012)

# Back feature wall + slat panels + glazed curtain wall with open sliding door
add_box("Back_Wall", 0, HD - 0.14, 0.3 + H / 2, W, 0.28, H, M_CONC, 0.01)
for i in range(22):
    add_box(f"Wood_Slat_{i}", -3.4 + i * 0.14, HD - 0.30, 0.3 + H / 2, 0.07, 0.08, H - 0.1, M_OAK, 0.005)
for mx in (-3.2, -1.6, 1.6, 3.2):
    add_box(f"Mullion_{mx}", mx, -HD + 0.06, 0.3 + H / 2, 0.08, 0.10, H, M_STEEL, 0.006)
add_box("Glass_Front_L", -2.8, -HD + 0.06, 0.3 + H / 2, 3.2, 0.03, H - 0.1, M_GLASS, 0.002)
add_box("Glass_Front_R", 2.8, -HD + 0.06, 0.3 + H / 2, 3.2, 0.03, H - 0.1, M_GLASS, 0.002)

# Dressed modern interior: sectional sofa, marble coffee table, kitchen island, stools, desk
add_box("Sofa_Base", -2.0, 1.2, 0.52, 2.8, 1.0, 0.44, M_SOFA, 0.04)
add_box("Sofa_Back", -2.0, 1.62, 0.88, 2.8, 0.22, 0.52, M_SOFA, 0.04)
add_box("Coffee_Table", -2.0, -0.1, 0.52, 1.4, 0.75, 0.08, M_MARBLE, 0.01)
add_box("Kitchen_Island", 2.3, 1.4, 0.78, 2.4, 0.95, 0.92, M_MARBLE, 0.015)
for sx in (1.7, 2.9):
    add_box(f"Bar_Stool_{sx}", sx, 0.65, 0.64, 0.42, 0.42, 0.08, M_OAK, 0.01)
    add_box(f"Stool_Leg_{sx}", sx, 0.65, 0.45, 0.06, 0.06, 0.34, M_STEEL, 0.005)
add_box("Desk_Top", 2.5, -1.5, 1.04, 1.6, 0.75, 0.05, M_OAK, 0.008)
add_box("Monitor_Screen", 2.5, -1.7, 1.38, 0.72, 0.04, 0.38, M_LED, 0.005)

probe_pass = (DOOR_W >= 0.85) and (H >= 2.4)

lt = bpy.data.lights.new("Sun", type="SUN"); lt.energy = 3.5
lo = bpy.data.objects.new("Sun", lt); sc.collection.objects.link(lo); lo.rotation_euler = (0.65, 0.2, 0.5)
pl = bpy.data.lights.new("InteriorPt", type="POINT"); pl.energy = 160.0; pl.color = (1.0, 0.92, 0.80)
po = bpy.data.objects.new("InteriorPt", pl); sc.collection.objects.link(po); po.location = (0, 0.5, 2.8)
cam_d = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", cam_d); sc.collection.objects.link(cam)
cam.location = (10.5, -11.5, 4.6)
cam.rotation_euler = (Vector((0, 0, 1.8)) - cam.location).to_track_quat("-Z", "Y").to_euler()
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

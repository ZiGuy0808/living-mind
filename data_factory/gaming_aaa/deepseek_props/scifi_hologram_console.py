import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector, Matrix

bpy.ops.wm.read_factory_settings(use_empty=True)

NAME = 'scifi_hologram_console'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Materials ----------
def make_mat(name, color, rough, metal, emit=None, emit_str=0.0):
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

mat_titanium = make_mat('Titanium_Dark', (0.09, 0.10, 0.12), 0.35, 0.95)
mat_chrome   = make_mat('Chrome_Trim',   (0.55, 0.58, 0.62), 0.18, 1.0)
mat_cyan     = make_mat('Cyan_Holo',     (0.05, 0.85, 1.0), 0.15, 0.0, emit=(0.1, 0.9, 1.0), emit_str=8.0)
mat_amber    = make_mat('Amber_LED',     (1.0, 0.55, 0.05), 0.25, 0.0, emit=(1.0, 0.55, 0.05), emit_str=6.0)
mat_rubber   = make_mat('Cable_Rubber',  (0.03, 0.03, 0.035), 0.85, 0.0)
mat_glass    = make_mat('Panel_Glass',   (0.02, 0.05, 0.08), 0.05, 0.0, emit=(0.05, 0.35, 0.5), emit_str=1.5)

# ---------- Helpers ----------
def new_obj(name, bm, mat):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob

def bevel_bm(bm, width=0.01, segs=2):
    bmesh.ops.bevel(bm, geom=list(bm.edges)+list(bm.verts), offset=width,
                    segments=segs, affect='EDGES', clamp_overlap=True)

def box(name, size, loc, mat, bevel=0.01, rot=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0: bevel_bm(bm, bevel, 2)
    ob = new_obj(name, bm, mat)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def cyl(name, r, h, loc, mat, segs=24, rot=(0,0,0), bevel=0.005):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                          radius1=r, radius2=r, depth=h)
    if bevel > 0: bevel_bm(bm, bevel, 2)
    ob = new_obj(name, bm, mat)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

def torus(name, R, r, loc, mat, segs=32, rsegs=12, rot=(0,0,0)):
    bm = bmesh.new()
    for i in range(segs):
        a = 2*math.pi*i/segs
        for j in range(rsegs):
            b = 2*math.pi*j/rsegs
            x = (R + r*math.cos(b))*math.cos(a)
            y = (R + r*math.cos(b))*math.sin(a)
            z = r*math.sin(b)
            bm.verts.new((x,y,z))
    bm.verts.ensure_lookup_table()
    for i in range(segs):
        for j in range(rsegs):
            v1 = bm.verts[i*rsegs + j]
            v2 = bm.verts[((i+1)%segs)*rsegs + j]
            v3 = bm.verts[((i+1)%segs)*rsegs + (j+1)%rsegs]
            v4 = bm.verts[i*rsegs + (j+1)%rsegs]
            bm.faces.new((v1,v2,v3,v4))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = new_obj(name, bm, mat)
    ob.location = loc
    ob.rotation_euler = rot
    return ob

# ---------- Console Housing ----------
# Main body: 2.2m wide, 0.9m deep, 0.85m tall
box('Housing_Base', (2.2, 0.9, 0.55), (0, 0, 0.275), mat_titanium, bevel=0.03)
# Angled top deck (chamfered front)
box('Housing_Deck', (2.15, 0.75, 0.12), (0, -0.05, 0.62), mat_titanium, bevel=0.02, rot=(math.radians(-18),0,0))
# Front angled panel
box('Housing_Front', (2.15, 0.08, 0.45), (0, -0.42, 0.35), mat_titanium, bevel=0.02, rot=(math.radians(15),0,0))
# Side chamfer panels
box('Side_L', (0.06, 0.85, 0.5), (-1.08, 0, 0.3), mat_titanium, bevel=0.015)
box('Side_R', (0.06, 0.85, 0.5), ( 1.08, 0, 0.3), mat_titanium, bevel=0.015)
# Chrome trim strips
box('Trim_Top', (2.18, 0.05, 0.03), (0, -0.42, 0.66), mat_chrome, bevel=0.008)
box('Trim_Bot', (2.18, 0.05, 0.03), (0, -0.42, 0.05), mat_chrome, bevel=0.008)

# ---------- Recessed Status Panels ----------
# Left panel
box('Panel_L_Frame', (0.55, 0.02, 0.28), (-0.65, -0.40, 0.55), mat_chrome, bevel=0.01, rot=(math.radians(-18),0,0))
box('Panel_L_Glass', (0.50, 0.015, 0.23), (-0.65, -0.41, 0.55), mat_glass, bevel=0.005, rot=(math.radians(-18),0,0))
# Right panel
box('Panel_R_Frame', (0.55, 0.02, 0.28), ( 0.65, -0.40, 0.55), mat_chrome, bevel=0.01, rot=(math.radians(-18),0,0))
box('Panel_R_Glass', (0.50, 0.015, 0.23), ( 0.65, -0.41, 0.55), mat_glass, bevel=0.005, rot=(math.radians(-18),0,0))
# Center display
box('Panel_C_Frame', (0.55, 0.02, 0.30), (0, -0.42, 0.55), mat_chrome, bevel=0.01, rot=(math.radians(-18),0,0))
box('Panel_C_Glass', (0.50, 0.015, 0.25), (0, -0.43, 0.55), mat_glass, bevel=0.005, rot=(math.radians(-18),0,0))

# LED indicator strips on panels
for i, x in enumerate([-0.85, -0.75, -0.65, -0.55, -0.45]):
    box(f'LED_L_{i}', (0.04, 0.01, 0.02), (x, -0.415, 0.62), mat_cyan, bevel=0.002, rot=(math.radians(-18),0,0))
for i, x in enumerate([0.45, 0.55, 0.65, 0.75, 0.85]):
    box(f'LED_R_{i}', (0.04, 0.01, 0.02), (x, -0.415, 0.62), mat_amber, bevel=0.002, rot=(math.radians(-18),0,0))

# ---------- Holographic Projector Emitter Ring ----------
# Central emitter on top deck
cyl('Emitter_Base', 0.22, 0.06, (0, 0.05, 0.70), mat_chrome, segs=32, bevel=0.008)
torus('Emitter_Ring_Outer', 0.20, 0.025, (0, 0.05, 0.74), mat_cyan, segs=32, rsegs=10)
torus('Emitter_Ring_Inner', 0.13, 0.018, (0, 0.05, 0.74), mat_cyan, segs=32, rsegs=10)
cyl('Emitter_Core', 0.09, 0.04, (0, 0.05, 0.75), mat_glass, segs=24, bevel=0.005)
# Emitter spokes
for i in range(6):
    a = 2*math.pi*i/6
    box(f'Emitter_Spoke_{i}', (0.14, 0.02, 0.015),
        (0.16*math.cos(a), 0.05+0.16*math.sin(a), 0.74),
        mat_chrome, bevel=0.003, rot=(0,0,a))

# ---------- Control Levers ----------
for i, x in enumerate([-0.35, 0.35]):
    # Lever base
    cyl(f'Lever_Base_{i}', 0.05, 0.04, (x, -0.15, 0.70), mat_chrome, segs=16, bevel=0.005)
    # Lever arm
    box(f'Lever_Arm_{i}', (0.03, 0.03, 0.22), (x, -0.15, 0.82), mat_titanium, bevel=0.005, rot=(math.radians(20),0,0))
    # Lever grip
    cyl(f'Lever_Grip_{i}', 0.035, 0.09, (x, -0.20, 0.92), mat_rubber, segs=16, bevel=0.008, rot=(math.radians(20),0,0))
    # Lever LED
    cyl(f'Lever_LED_{i}', 0.015, 0.01, (x, -0.15, 0.72), mat_cyan, segs=12, bevel=0.002)

# ---------- Floor Cable Conduits ----------
# Conduits running from console back to floor
for i, x in enumerate([-0.7, -0.35, 0.0, 0.35, 0.7]):
    # Vertical drop
    cyl(f'Conduit_V_{i}', 0.035, 0.35, (x, 0.42, 0.18), mat_rubber, segs=12, bevel=0.004)
    # Horizontal run
    cyl(f'Conduit_H_{i}', 0.035, 0.55, (x, 0.68, 0.03), mat_rubber, segs=12, bevel=0.004, rot=(math.radians(90),0,0))
    # Connector collar
    cyl(f'Conduit_C_{i}', 0.045, 0.04, (x, 0.42, 0.35), mat_chrome, segs=12, bevel=0.005)

# ---------- Ventilation Grille ----------
for i in range(6):
    box(f'Vent_{i}', (0.35, 0.02, 0.015), (0, 0.44, 0.15 + i*0.04), mat_chrome, bevel=0.002)

# ---------- Finalize ----------
total_tris = 0
mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)
        mesh_cnt += 1

# Export
bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB', export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False, apply_unit_scale=True)

print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": total_tris >= 600}))
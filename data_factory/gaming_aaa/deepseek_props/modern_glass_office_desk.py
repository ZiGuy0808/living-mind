import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
NAME = 'modern_glass_office_desk'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def mat(name, color, rough, metal, emit=None, estr=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if emit:
        b.inputs['Emission Color'].default_value = (*emit, 1.0)
        b.inputs['Emission Strength'].default_value = estr
    return m

M_ALU   = mat('BrushedAluminum', (0.72, 0.74, 0.76), 0.28, 1.0)
M_GLASS = mat('TemperedGlass',   (0.55, 0.72, 0.78), 0.05, 0.0)
M_GLASS.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value = 0.35
M_GLASS.blend_method = 'BLEND'
M_DARK  = mat('MatteBlack',      (0.05, 0.05, 0.06), 0.55, 0.2)
M_FAB   = mat('ChairFabric',     (0.12, 0.13, 0.15), 0.85, 0.0)
M_SCREEN= mat('ScreenEmission',  (0.02, 0.05, 0.10), 0.15, 0.0, emit=(0.25, 0.55, 1.0), estr=6.0)
M_PAPER = mat('Paper',           (0.90, 0.88, 0.82), 0.75, 0.0)
M_COVER = mat('NotebookCover',   (0.35, 0.10, 0.10), 0.55, 0.0)
M_LAMP  = mat('LampGlow',        (1.0, 0.85, 0.55), 0.2, 0.0, emit=(1.0, 0.82, 0.5), estr=8.0)

def new_obj(name, bm, material):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

def box(name, size, loc, material, bevel=0.008, seg=2, rot=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=seg, affect='EDGES')
    ob = new_obj(name, bm, material)
    ob.location = loc; ob.rotation_euler = rot
    return ob

def cyl(name, r, h, loc, material, seg=24, rot=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r, radius2=r, depth=h)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.004, segments=1, affect='EDGES')
    ob = new_obj(name, bm, material)
    ob.location = loc; ob.rotation_euler = rot
    return ob

# --- Desk frame (brushed aluminum) ---
box('DeskTop_Glass', (1.80, 0.85, 0.012), (0, 0, 0.744), M_GLASS, bevel=0.004, seg=2)
box('DeskFrame_Apron', (1.78, 0.83, 0.03), (0, 0, 0.720), M_ALU, bevel=0.006)
for sx in (-0.82, 0.82):
    for sy in (-0.36, 0.36):
        box(f'Leg_{sx}_{sy}', (0.05, 0.05, 0.70), (sx, sy, 0.35), M_ALU, bevel=0.006)
box('CrossBar_L', (0.04, 0.72, 0.04), (-0.82, 0, 0.10), M_ALU, bevel=0.005)
box('CrossBar_R', (0.04, 0.72, 0.04), ( 0.82, 0, 0.10), M_ALU, bevel=0.005)
box('CrossBar_F', (1.64, 0.04, 0.04), (0, -0.36, 0.10), M_ALU, bevel=0.005)
box('CrossBar_B', (1.64, 0.04, 0.04), (0,  0.36, 0.10), M_ALU, bevel=0.005)

# --- Ultrawide monitor ---
box('Monitor_Base', (0.42, 0.22, 0.012), (0.0, 0.28, 0.756), M_DARK, bevel=0.004)
box('Monitor_Neck', (0.06, 0.05, 0.28), (0.0, 0.30, 0.90), M_DARK, bevel=0.004)
box('Monitor_Body', (0.86, 0.03, 0.34), (0.0, 0.30, 1.10), M_DARK, bevel=0.006)
box('Monitor_Screen', (0.82, 0.005, 0.30), (0.0, 0.283, 1.10), M_SCREEN, bevel=0.002)

# --- Desk lamp ---
cyl('Lamp_Base', 0.09, 0.02, (-0.62, 0.22, 0.760), M_DARK, seg=32)
cyl('Lamp_Arm', 0.012, 0.42, (-0.62, 0.22, 0.97), M_ALU, seg=16)
box('Lamp_Head', (0.16, 0.10, 0.05), (-0.62, 0.16, 1.18), M_DARK, bevel=0.008)
box('Lamp_Glow', (0.13, 0.08, 0.006), (-0.62, 0.16, 1.152), M_LAMP, bevel=0.002)

# --- Stacked notebooks ---
box('Notebook_1', (0.22, 0.30, 0.022), (0.55, 0.05, 0.762), M_COVER, bevel=0.004)
box('Notebook_1_Pages', (0.21, 0.29, 0.016), (0.55, 0.05, 0.762), M_PAPER, bevel=0.002)
box('Notebook_2', (0.20, 0.28, 0.020), (0.56, 0.06, 0.784), M_COVER, bevel=0.004, rot=(0,0,0.12))
box('Notebook_2_Pages', (0.19, 0.27, 0.014), (0.56, 0.06, 0.784), M_PAPER, bevel=0.002, rot=(0,0,0.12))
box('Notebook_3', (0.18, 0.26, 0.018), (0.54, 0.04, 0.804), M_COVER, bevel=0.004, rot=(0,0,-0.08))
box('Notebook_3_Pages', (0.17, 0.25, 0.012), (0.54, 0.04, 0.804), M_PAPER, bevel=0.002, rot=(0,0,-0.08))

# --- Ergonomic chair ---
box('Chair_Seat', (0.50, 0.50, 0.08), (0.0, -0.55, 0.46), M_FAB, bevel=0.03, seg=3)
box('Chair_Back', (0.48, 0.07, 0.55), (0.0, -0.80, 0.78), M_FAB, bevel=0.025, seg=3, rot=(0.12,0,0))
box('Chair_BackFrame', (0.50, 0.03, 0.58), (0.0, -0.83, 0.78), M_DARK, bevel=0.008, rot=(0.12,0,0))
cyl('Chair_Column', 0.035, 0.36, (0.0, -0.55, 0.24), M_ALU, seg=20)
for i in range(5):
    a = i * (2*math.pi/5)
    box(f'Chair_Spoke_{i}', (0.30, 0.04, 0.03),
        (0.15*math.cos(a), -0.55 + 0.15*math.sin(a), 0.06),
        M_DARK, bevel=0.005, rot=(0,0,a))
    cyl(f'Chair_Caster_{i}', 0.03, 0.04,
        (0.28*math.cos(a), -0.55 + 0.28*math.sin(a), 0.03),
        M_DARK, seg=16, rot=(math.pi/2,0,0))
box('Chair_ArmL', (0.05, 0.30, 0.04), (-0.28, -0.55, 0.62), M_DARK, bevel=0.008)
box('Chair_ArmR', (0.05, 0.30, 0.04), ( 0.28, -0.55, 0.62), M_DARK, bevel=0.008)
box('Chair_ArmPostL', (0.04, 0.04, 0.16), (-0.28, -0.55, 0.54), M_ALU, bevel=0.004)
box('Chair_ArmPostR', (0.04, 0.04, 0.16), ( 0.28, -0.55, 0.54), M_ALU, bevel=0.004)

# --- Keyboard + mouse ---
box('Keyboard', (0.42, 0.14, 0.018), (0.0, -0.18, 0.760), M_DARK, bevel=0.004)
box('Mouse', (0.07, 0.11, 0.03), (0.30, -0.18, 0.766), M_DARK, bevel=0.012, seg=3)

# --- Telemetry ---
total_tris = 0; mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        mesh_cnt += 1
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)

bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB', export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False, apply_unit_scale=True)
print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": total_tris >= 600}))
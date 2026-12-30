import bpy, bmesh, json, math
from pathlib import Path
from mathutils import Vector, Matrix

NAME = 'wrought_iron_lantern_rack'
OUT_DIR = Path('/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

# ---------- Materials ----------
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

M_IRON   = mat('WroughtIron',   (0.045, 0.045, 0.050), 0.55, 0.95)
M_IRON2  = mat('IronRust',      (0.14, 0.075, 0.045),  0.80, 0.70)
M_AMBER  = mat('AmberGlass',    (0.85, 0.42, 0.08),    0.15, 0.0, (1.0, 0.55, 0.15), 1.6)
M_FLAME  = mat('FlameCore',     (1.0, 0.75, 0.25),     0.30, 0.0, (1.0, 0.62, 0.18), 9.0)
M_WOOD   = mat('WallPlate',     (0.20, 0.13, 0.08),    0.70, 0.0)
M_BRASS  = mat('Brass',         (0.55, 0.40, 0.12),    0.35, 1.0)

# ---------- Helpers ----------
def new_obj(name, bm, material):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material)
    return ob

def bevel_bm(bm, width=0.004, seg=2):
    bmesh.ops.bevel(bm, geom=list(bm.edges)+list(bm.verts), offset=width,
                    segments=seg, affect='EDGES', clamp_overlap=True)

def box(name, size, loc, material, bev=0.004, rot=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bev > 0: bevel_bm(bm, bev, 2)
    if rot: bmesh.ops.rotate(bm, cent=(0,0,0), matrix=rot, verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return new_obj(name, bm, material)

def cyl(name, r, h, loc, material, seg=16, rot=None, bev=0.003):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg,
                          radius1=r, radius2=r, depth=h)
    if bev > 0: bevel_bm(bm, bev, 2)
    if rot: bmesh.ops.rotate(bm, cent=(0,0,0), matrix=rot, verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return new_obj(name, bm, material)

def torus(name, R, r, loc, material, maj=16, minr=8, rot=None):
    bm = bmesh.new()
    for i in range(maj):
        a = 2*math.pi*i/maj
        for j in range(minr):
            b = 2*math.pi*j/minr
            x = (R + r*math.cos(b))*math.cos(a)
            y = (R + r*math.cos(b))*math.sin(a)
            z = r*math.sin(b)
            bm.verts.new((x, y, z))
    bm.verts.ensure_lookup_table()
    for i in range(maj):
        for j in range(minr):
            v0 = bm.verts[i*minr + j]
            v1 = bm.verts[((i+1)%maj)*minr + j]
            v2 = bm.verts[((i+1)%maj)*minr + (j+1)%minr]
            v3 = bm.verts[i*minr + (j+1)%minr]
            bm.faces.new((v0, v1, v2, v3))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if rot: bmesh.ops.rotate(bm, cent=(0,0,0), matrix=rot, verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return new_obj(name, bm, material)

# ---------- Wall plate ----------
box('WallPlate', (0.30, 0.035, 0.42), (0, 0.0175, 0.0), M_WOOD, 0.006)
for z in (-0.16, 0.16):
    for x in (-0.11, 0.11):
        cyl('Bolt', 0.012, 0.02, (x, -0.005, z), M_BRASS, 10,
            rot=Matrix.Rotation(math.radians(90), 3, 'X'), bev=0.002)

# ---------- Bracket arm (curved scroll) ----------
# main horizontal arm
box('ArmMain', (0.62, 0.030, 0.030), (0.31, 0.045, 0.10), M_IRON, 0.005)
# diagonal brace
box('ArmBrace', (0.42, 0.024, 0.024), (0.20, 0.045, -0.02), M_IRON, 0.004,
    rot=Matrix.Rotation(math.radians(-38), 3, 'Y'))
# scroll curl at end
torus('Scroll', 0.055, 0.011, (0.60, 0.045, 0.10), M_IRON, 18, 8,
      rot=Matrix.Rotation(math.radians(90), 3, 'X'))
# decorative scroll under arm
torus('Scroll2', 0.040, 0.009, (0.42, 0.045, 0.045), M_IRON, 16, 8,
      rot=Matrix.Rotation(math.radians(90), 3, 'X'))
# hanging hook at arm tip
cyl('HookStem', 0.010, 0.09, (0.60, 0.045, 0.055), M_IRON, 10)
torus('HookRing', 0.028, 0.008, (0.60, 0.045, 0.005), M_IRON, 16, 8,
      rot=Matrix.Rotation(math.radians(90), 3, 'X'))

# ---------- Chain links ----------
for i in range(4):
    z = -0.03 - i*0.055
    rot = Matrix.Rotation(math.radians(90 if i % 2 else 0), 3, 'Z') @ Matrix.Rotation(math.radians(90), 3, 'X')
    torus(f'Link{i}', 0.022, 0.006, (0.60, 0.045, z), M_IRON, 14, 6, rot=rot)

# ---------- Lantern ----------
LZ = -0.30   # lantern center
LX, LY = 0.60, 0.045
# top cap (hexagonal)
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6,
                      radius1=0.115, radius2=0.045, depth=0.075)
bevel_bm(bm, 0.004, 2)
bmesh.ops.translate(bm, vec=Vector((LX, LY, LZ+0.145)), verts=bm.verts)
new_obj('LanternCap', bm, M_IRON)
# finial
cyl('Finial', 0.014, 0.05, (LX, LY, LZ+0.205), M_BRASS, 10)
torus('FinialRing', 0.020, 0.006, (LX, LY, LZ+0.235), M_BRASS, 14, 6,
      rot=Matrix.Rotation(math.radians(90), 3, 'X'))
# bottom base
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6,
                      radius1=0.095, radius2=0.115, depth=0.055)
bevel_bm(bm, 0.004, 2)
bmesh.ops.translate(bm, vec=Vector((LX, LY, LZ-0.145)), verts=bm.verts)
new_obj('LanternBase', bm, M_IRON)
# glass panels (6 amber)
for i in range(6):
    a = math.radians(60*i + 30)
    px = LX + 0.098*math.cos(a)
    py = LY + 0.098*math.sin(a)
    box(f'Glass{i}', (0.012, 0.095, 0.235), (px, py, LZ), M_AMBER, 0.002,
        rot=Matrix.Rotation(a, 3, 'Z'))
# vertical iron ribs
for i in range(6):
    a = math.radians(60*i)
    px = LX + 0.108*math.cos(a)
    py = LY + 0.108*math.sin(a)
    box(f'Rib{i}', (0.014, 0.014, 0.245), (px, py, LZ), M_IRON, 0.003,
        rot=Matrix.Rotation(a, 3, 'Z'))
# flame core
bm = bmesh.new()
bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.032)
bmesh.ops.scale(bm, vec=Vector((1.0, 1.0, 1.7)), verts=bm.verts)
bmesh.ops.translate(bm, vec=Vector((LX, LY, LZ-0.02)), verts=bm.verts)
new_obj('Flame', bm, M_FLAME)
# candle stub
cyl('Candle', 0.022, 0.06, (LX, LY, LZ-0.10), M_WOOD, 12)

# ---------- Coat / tool hooks on wall plate ----------
for i, hx in enumerate((-0.09, 0.0, 0.09)):
    # hook arm
    cyl(f'HookArm{i}', 0.008, 0.075, (hx, -0.035, -0.05), M_IRON, 10,
        rot=Matrix.Rotation(math.radians(90), 3, 'X'))
    # upturned tip
    torus(f'HookTip{i}', 0.020, 0.007, (hx, -0.072, -0.032), M_IRON, 14, 6,
          rot=Matrix.Rotation(math.radians(90), 3, 'X'))
    # small ball finial
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.011)
    bmesh.ops.translate(bm, vec=Vector((hx, -0.072, -0.012)), verts=bm.verts)
    new_obj(f'HookBall{i}', bm, M_BRASS)

# ---------- Telemetry ----------
total_tris = 0
mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        mesh_cnt += 1
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)

# ---------- Export ----------
bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB',
                          export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False,
                         apply_unit_scale=True)

print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt,
                                "materials": len(bpy.data.materials),
                                "probe_pass": total_tris >= 600}))
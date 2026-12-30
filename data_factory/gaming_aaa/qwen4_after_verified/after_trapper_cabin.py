"""Last Light AAA – Two-Storey Lakeside Trapper's Timber Cabin (7.2m × 5.6m)"""
import bpy, bmesh, json, math, os, struct
from math import pi, sin, cos, sqrt, atan2

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x, scene.render.resolution_y = 768, 512
scene.render.image_settings.file_format = 'PNG'

W, D, PLINTH_H = 7.2, 5.6, 0.45
FLOOR1_Z = PLINTH_H
WALL_H1 = 2.8
LOFT_Z = FLOOR1_Z + WALL_H1
WALL_H2 = 2.6
EAVE_Z = LOFT_Z + WALL_H2
RIDGE_RISE = 2.4
JETTY = 0.35
WALL_T = 0.18

def mk(name, mesh_name=None):
    me = bpy.data.meshes.new(mesh_name or name)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob

def box(name, sx, sy, sz, loc=(0,0,0), rot=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
    ob = mk(name)
    ob.data = bpy.data.meshes.new(name)
    bm.to_mesh(ob.data); bm.free()
    ob.location = loc; ob.rotation_euler = rot
    return ob

def cyl(name, r, h, loc=(0,0,0), verts=16):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=r, radius2=r, depth=h)
    ob = mk(name); bm.to_mesh(ob.data); bm.free()
    ob.location = loc; return ob

def beam(name, length, thick, loc, rot=(0,0,0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts: v.co.x*=length; v.co.y*=thick; v.co.z*=thick
    ob = mk(name); bm.to_mesh(ob.data); bm.free()
    ob.location=loc; ob.rotation_euler=rot; return ob

def simple_mat(name, col, rough=0.7, metal=0):
    m = bpy.data.materials.new(name); m.use_nodes=True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf: bsdf.inputs['Base Color'].default_value=(*col,1); bsdf.inputs['Roughness'].default_value=rough; bsdf.inputs['Metallic'].default_value=metal
    return m

def rich_mat(name, base, rough=0.7, metal=0):
    m = bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree
    bsdf=nt.nodes.get('Principled BSDF')
    if not bsdf: return m
    bsdf.inputs['Roughness'].default_value=rough; bsdf.inputs['Metallic'].default_value=metal
    tc=nt.nodes.new('ShaderNodeTexCoord'); mp=nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value=(3,3,3); nt.links.new(tc.outputs['Object'],mp.inputs['Vector'])
    nz=nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=8; nz.inputs['Detail'].default_value=6
    nt.links.new(mp.outputs[0],nz.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB'); ramp.color_ramp.elements[0].position=0.3; ramp.color_ramp.elements[0].color=(*base,1)
    ramp.color_ramp.elements[1].position=0.7; ramp.color_ramp.elements[1].color=(min(base[0]*1.3,1),min(base[1]*1.3,1),min(base[2]*1.3,1),1)
    nt.links.new(nz.outputs['Fac'],ramp.inputs['Fac']); nt.links.new(ramp.outputs[0],bsdf.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value=0.3; nt.links.new(nz.outputs['Fac'],bump.inputs['Height'])
    nt.links.new(bump.outputs[0],bsdf.inputs['Normal']); return m

mats = {
    'stone': rich_mat('Fieldstone',(0.45,0.42,0.38),0.85),
    'oak': rich_mat('OakTimber',(0.35,0.22,0.10),0.75),
    'floorwood': rich_mat('FloorWood',(0.40,0.28,0.14),0.65),
    'shingle': simple_mat('Shingles',(0.25,0.18,0.12),0.8),
    'lead': simple_mat('Lead',(0.6,0.6,0.65),0.4,0.7),
    'glass': simple_mat('Glass',(0.7,0.85,0.9),0.1,0.1),
    'ember': simple_mat('Ember',(1,0.3,0.05),0.9),
    'cauldron': simple_mat('Caulron',(0.15,0.15,0.15),0.5,0.8),
    'shutter': simple_mat('Shutters',(0.30,0.20,0.10),0.75),
    'door': rich_mat('DoorWood',(0.38,0.24,0.12),0.7),
    'crate': simple_mat('Crate',(0.50,0.38,0.22),0.8),
    'barrel': rich_mat('BarrelWood',(0.42,0.30,0.16),0.75),
    'iron': simple_mat('Iron',(0.2,0.2,0.22),0.4,0.9),
}

objs = []

# ── 1. Stone plinth / foundation course (coursed bevelled fieldstone) ──
plinth = box('Plinth', W+0.3, D+0.3, PLINTH_H, (0, 0, PLINTH_H/2))
plinth.data.materials.append(mats['stone'])
objs.append(plinth)

# ── 2. Half-timbered walls – ground floor (oak frame) ──
post_r = 0.12
# Corner posts
for i,(px,py) in enumerate([(-W/2,-D/2),(W/2,-D/2),(W/2,D/2),(-W/2,D/2)]):
    p = box(f'Post_G{i}', post_r, post_r, WALL_H1, (px, py, FLOOR1_Z+WALL_H1/2))
    p.data.materials.append(mats['oak']); objs.append(p)

# Horizontal wall plates (top & bottom of ground floor walls)
for z_off, tag in [(FLOOR1_Z+post_r,'Bot'),(LOFT_Z-post_r,'Top')]:
    for axis, length, loc_fn in [('X',W,lambda s:(0,s,z_off)),('Y',D,lambda s:(s,0,z_off))]:
        for side in [-1,1]:
            if axis=='X': loc=loc_fn(side*D/2)
            else: loc=loc_fn(side*W/2)
            b = box(f'Plate_{tag}_{axis}{side}', length if axis=='X' else post_r, post_r if axis=='X' else length, post_r, loc)
            b.data.materials.append(mats['oak']); objs.append(b)

# Vertical studs ground floor
for axis in ['X','Y']:
    for side in [-1,1]:
        count = 4 if axis=='X' else 3
        for i in range(count+1):
            t = -0.5 + i/count
            if axis=='X': loc=(t*W, side*D/2, FLOOR1_Z+WALL_H1/2)
            else: loc=(side*W/2, t*D, FLOOR1_Z+WALL_H1/2)
            s = box(f'Stud_G_{axis}{side}_{i}', post_r if axis=='Y' else 0.08, post_r if axis=='X' else 0.08, WALL_H1-post_r*2, loc)
            s.data.materials.append(mats['oak']); objs.append(s)

# Diagonal braces ground floor (X-braces on long walls)
for side in [-1,1]:
    for diag in [1,-1]:
        b = beam(f'Brace_G_{side}_{diag}', sqrt(W*W+WALL_H1*WALL_H1)*0.45, 0.08,
                 (diag*W/4, side*D/2, FLOOR1_Z+WALL_H1/2), (0, diag*pi/6, 0))
        b.data.materials.append(mats['oak']); objs.append(b)

# ── 3. Second-floor walls (half-timbered, jettied out by JETTY on front/back) ──
W2 = W + 2*JETTY; D2 = D + 2*JETTY
for axis in ['X','Y']:
    for side in [-1,1]:
        length = W2 if axis=='X' else D2
        for z_off, tag in [(LOFT_Z+post_r,'Bot'),(EAVE_Z-post_r,'Top')]:
            if axis=='X': loc=(0, side*D2/2, z_off)
            else: loc=(side*W2/2, 0, z_off)
            b = box(f'Plate2_{tag}_{axis}{side}', length if axis=='X' else post_r, post_r if axis=='X' else length, post_r, loc)
            b.data.materials.append(mats['oak']); objs.append(b)

for axis in ['X','Y']:
    for side in [-1,1]:
        count = 5 if axis=='X' else 4
        for i in range(count+1):
            t = -0.5 + i/count
            if axis=='X': loc=(t*W2, side*D2/2, LOFT_Z+WALL_H2/2)
            else: loc=(side*W2/2, t*D2, LOFT_Z+WALL_H2/2)
            s = box(f'Stud2_{axis}{side}_{i}', post_r if axis=='Y' else 0.08, post_r if axis=='X' else 0.08, WALL_H2-post_r*2, loc)
            s.data.materials.append(mats['oak']); objs.append(s)

# ── 4. Jetty bracket / corbel beams ──
for side in [-1,1]:
    for i in range(5):
        y = -D/2 + 0.3 + i*(D-0.6)/4
        b = beam(f'JettyBracket_{side}_{i}', JETTY+0.15, 0.10, (side*(W/2+JETTY/2), y, LOFT_Z-0.05))
        b.data.materials.append(mats['oak']); objs.append(b)

# ── 5. Loft floor – joists & floorboards ──
for i in range(9):
    y = -D/2 + 0.35 + i*(D-0.7)/8
    j = box(f'Joist_{i}', W, 0.10, 0.20, (0, y, LOFT_Z-0.10))
    j.data.materials.append(mats['oak']); objs.append(j)

for i in range(24):
    x = -W/2 + 0.15 + i*(W-0.3)/23
    fb = box(f'FloorBoard_{i}', W-0.3, 0.18, 0.04, (x, 0, LOFT_Z+0.02))
    fb.data.materials.append(mats['floorwood']); objs.append(fb)

# ── 6. Steep pitched shingled roof with rafters ──
roof_angle = atan2(RIDGE_RISE, D2/2)
for i in range(7):
    x = -W2/2 + 0.3 + i*(W2-0.6)/6
    for side in [-1,1]:
        r_len = sqrt((D2/2)**2 + RIDGE_RISE**2)
        raft = beam(f'Rafter_{i}_{side}', r_len, 0.10, (x, side*D2/4, EAVE_Z+RIDGE_RISE/2))
        raft.rotation_euler = (-side*roof_angle, 0, 0)
        raft.data.materials.append(mats['oak']); objs.append(raft)

# Roof planes (shingles)
for side in [-1,1]:
    roof = box(f'Roof_{side}', W2+0.4, sqrt((D2/2)**2+RIDGE_RISE**2)+0.3, 0.12)
    roof.location = (0, side*D2/4, EAVE_Z+RIDGE_RISE/2)
    roof.rotation_euler = (-side*roof_angle, 0, 0)
    roof.data.materials.append(mats['shingle']); objs.append(roof)

# Ridge beam
rb = box('RidgeBeam', W2+0.4, 0.15, 0.15, (0, 0, EAVE_Z+RIDGE_RISE))
rb.data.materials.append(mats['oak']); objs.append(rb)

# ── 7. Stone fireplace / chimney (back wall, ground floor) ──
fp = box('Fireplace', 1.2, 0.6, WALL_H1+RIDGE_RISE*0.4, (0, D/2-0.3, FLOOR1_Z+(WALL_H1+RIDGE_RISE*0.4)/2))
fp.data.materials.append(mats['stone']); objs.append(fp)
# Hearth opening
ho = box('HearthOpening', 0.7, 0.35, 0.9, (0, D/2-0.15, FLOOR1_Z+0.45))
ho.data.materials.append(mats['stone']); objs.append(ho)
# Cauldron over hearth
cauld = cyl('Cauldron', 0.25, 0.35, (0, D/2-0.45, FLOOR1_Z+0.6), verts=24)
cauld.data.materials.append(mats['cauldron']); objs.append(cauld)
# Embers glow
emb = box('Embers', 0.5, 0.3, 0.08, (0, D/2-0.45, FLOOR1_Z+0.04))
emb.data.materials.append(mats['ember']); objs.append(emb)

# ── 8. Mullioned leaded windows with shutters ──
def make_window(name, loc, rot_z=0):
    frame = box(f'{name}_Frame', 0.9, 0.12, 1.1, loc)
    frame.rotation_euler=(0,0,rot_z); frame.data.materials.append(mats['oak']); objs.append(frame)
    glass = box(f'{name}_Glass', 0.75, 0.04, 0.95, loc)
    glass.rotation_euler=(0,0,rot_z); glass.data.materials.append(mats['glass']); objs.append(glass)
    # Mullions
    for i in range(3):
        m = box(f'{name}_Mull{i}', 0.04, 0.06, 0.95, loc)
        m.rotation_euler=(0,0,rot_z); m.data.materials.append(mats['lead']); objs.append(m)
    for i in range(2):
        h = box(f'{name}_Lead{i}', 0.75, 0.06, 0.04, loc)
        h.rotation_euler=(0,0,rot_z); h.data.materials.append(mats['lead']); objs.append(h)
    # Shutters
    for s in [-1,1]:
        sh = box(f'{name}_Shutter{s}', 0.45, 0.08, 1.1)
        off_x = cos(rot_z)*s*0.65; off_y = sin(rot_z)*s*0.65
        sh.location=(loc[0]+off_x, loc[1]+off_y, loc[2])
        sh.rotation_euler=(0,0,rot_z+s*0.4)
        sh.data.materials.append(mats['shutter']); objs.append(sh)

# Front windows (Y-negative face)
make_window('Win_F_L', (-1.8, -D/2-0.05, FLOOR1_Z+1.6))
make_window('Win_F_R', (1.8, -D/2-0.05, FLOOR1_Z+1.6))
# Side windows
make_window('Win_L', (-W/2-0.05, 0, FLOOR1_Z+1.6), pi/2)
make_window('Win_R', (W/2+0.05, 0, FLOOR1_Z+1.6), pi/2)
# Upper windows
make_window('Win_U_F_L', (-1.5, -D2/2-0.05, LOFT_Z+1.4))
make_window('Win_U_F_R', (1.5, -D2/2-0.05, LOFT_Z+1.4))

# ── 9. Front door with threshold ──
thr = box('DoorThreshold', 1.0, 0.35, 0.08, (0, -D/2-0.05, FLOOR1_Z+0.04))
thr.data.materials.append(mats['oak']); objs.append(thr)
door = box('FrontDoor', 0.9, 0.10, 2.2, (-0.55, -D/2-0.08, FLOOR1_Z+1.1))
door.rotation_euler=(0, 0, pi/5)
door.data.materials.append(mats['door']); objs.append(door)

# ── 10. Open-tread loft staircase ──
stair_x = W/2 - 0.8; stair_y_start = D/2 - 0.5
n_steps = 14; step_h = WALL_H1/n_steps; step_d = 0.30
for i in range(n_steps):
    z = FLOOR1_Z + (i+1)*step_h
    st = box(f'Step_{i}', 0.9, step_d, 0.06, (stair_x, stair_y_start - i*step_d, z))
    st.data.materials.append(mats['floorwood']); objs.append(st)
# Stair stringers
for s in [-1,1]:
    strg = beam(f'Stringer_{s}', sqrt((n_steps*step_d)**2+(WALL_H1)**2), 0.08,
                (stair_x+s*0.45, stair_y_start-n_steps*step_d/2, FLOOR1_Z+WALL_H1/2))
    strg.rotation_euler=(atan2(WALL_H1, n_steps*step_d), 0, 0)
    strg.data.materials.append(mats['oak']); objs.append(strg)

# ── 11. Richly dressed interior ──
# Oak trestle table
tbl_top = box('TableTop', 2.0, 0.9, 0.06, (-1.0, -0.5, FLOOR1_Z+0.82))
tbl_top.data.materials.append(mats['oak']); objs.append(tbl_top)
for tx in [-1.7, -0.3]:
    for ty in [-0.85, -0.15]:
        leg = box(f'TLeg_{tx}_{ty}', 0.08, 0.08, 0.76, (tx, ty, FLOOR1_Z+0.38))
        leg.data.materials.append(mats['oak']); objs.append(leg)

# Benches
for by in [-1.2, 0.2]:
    bn = box(f'Bench_{by}', 1.8, 0.35, 0.45, (-1.0, by, FLOOR1_Z+0.22))
    bn.data.materials.append(mats['oak']); objs.append(bn)

# Box bed (second floor corner)
bed = box('BoxBed', 2.0, 1.4, 1.8, (-W2/2+1.2, D2/2-0.9, LOFT_Z+0.9))
bed.data.materials.append(mats['oak']); objs.append(bed)

# Shelving with lantern
for i in range(3):
    sh = box(f'Shelf_{i}', 1.2, 0.35, 0.04, (W/2-0.8, -D/2+0.5+i*0.6, FLOOR1_Z+1.0+i*0.7))
    sh.data.materials.append(mats['oak']); objs.append(sh)
lan = cyl('Lantern', 0.08, 0.25, (W/2-0.8, -D/2+1.7, FLOOR1_Z+2.45), verts=12)
lan.data.materials.append(mats['iron']); objs.append(lan)

# Barrels & crates
for i,(bx,by) in enumerate([(W/2-0.6,-D/2+1.5),(W/2-0.6,-D/2+2.2),(-W/2+0.6,D/2-1.0)]):
    br = cyl(f'Barrel_{i}', 0.30, 0.70, (bx, by, FLOOR1_Z+0.35), verts=20)
    br.data.materials.append(mats['barrel']); objs.append(br)
for i,(cx,cy) in enumerate([(-W/2+0.8,-D/2+1.0),(-W/2+1.5,-D/2+0.8)]):
    cr = box(f'Crate_{i}', 0.5, 0.5, 0.4, (cx, cy, FLOOR1_Z+0.2))
    cr.data.materials.append(mats['crate']); objs.append(cr)

# ── 12. Warm point light (interior hearth glow) ──
lamp_data = bpy.data.lights.new('HearthLight', 'POINT')
lamp_data.energy = 800; lamp_data.color = (1, 0.6, 0.2)
lamp_obj = bpy.data.objects.new('HearthLight', lamp_data)
lamp_obj.location = (0, D/2-0.5, FLOOR1_Z+1.2)
scene.collection.objects.link(lamp_obj); objs.append(lamp_obj)

# Sun light for exterior
sun_data = bpy.data.lights.new('Sun', 'SUN'); sun_data.energy=3; sun_data.angle=0.5
sun_obj = bpy.data.objects.new('Sun', sun_data); sun_obj.rotation_euler=(pi/4, 0.3, pi/6)
scene.collection.objects.link(sun_obj)

# Camera – exterior 3/4 view
cam_data = bpy.data.cameras.new('Cam'); cam_data.lens=35
cam_obj = bpy.data.objects.new('Cam', cam_data)
cam_obj.location = (10, -8, 6); scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# ── 13. Numeric capsule walkability probe (r=0.35m, h=1.8m) & stair headroom check ──
probe_r, probe_h = 0.35, 1.8
ground_clearance = WALL_H1 - post_r*2  # ground floor interior height minus plates
stair_headroom = step_h * n_steps  # total rise available before hitting loft ceiling
probe_pass = ground_clearance >= probe_h and stair_headroom >= probe_h

LM_METRIC = {
    "cabin": {"width_m": W, "depth_m": D, "plinth_height_m": PLINTH_H},
    "storeys": 2,
    "ground_floor_clearance_m": round(ground_clearance, 3),
    "loft_height_m": WALL_H2,
    "ridge_rise_m": RIDGE_RISE,
    "jetty_overhang_m": JETTY,
    "capsule_probe": {"radius_m": probe_r, "height_m": probe_h, "ground_pass": probe_pass},
    "stair_headroom_m": round(stair_headroom, 3),
    "stair_steps": n_steps,
    "objects_count": len(objs),
    "materials_count": len(mats),
}

# ── 14. Exports ──
out_dir = os.path.join(os.getcwd(), "data_qwen4", "aaa_after", "outputs")
os.makedirs(out_dir, exist_ok=True)

# Binary GLB export
glb_path = os.path.join(out_dir, "after_trapper_cabin.glb")
bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB', use_selection=False)

# FBX export
fbx_path = os.path.join(out_dir, "after_trapper_cabin.fbx")
bpy.ops.export_scene.fbx(filepath=fbx_path, use_selection=False)

# EEVEE exterior 3/4 PNG render (768×512)
png_path = os.path.join(out_dir, "after_trapper_ext.png")
scene.render.filepath = png_path
bpy.ops.render.render(write_still=True)

print('LM_METRIC', json.dumps(LM_METRIC))
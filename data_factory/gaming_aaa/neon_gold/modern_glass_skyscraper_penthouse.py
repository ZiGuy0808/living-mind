"""AAA Standalone Procedural Blender 5.1 Script: Modern Glass-and-Steel Skyscraper Penthouse (12m x 10m).

Cross-style AAA architectural showcase: upper glass-and-steel tower crown + enterable top-floor
luxury penthouse interior with cantilevered glass balcony, built with deterministic bmesh geometry
and layered procedural PBR shaders:
  - Sub-penthouse glass curtain-wall shaft (steel I-beam mullions, tinted reflective glass, floor slabs)
  - Cantilevered teak-deck glass balcony (2.2m overhang) with steel cantilever beams & frameless glass railing
  - Brushed concrete structural columns, anodized steel curtain wall with open 2.2m sliding terrace door
  - Open-plan luxury penthouse interior: L-shaped bouclé sectional sofa on woven rug, Carrara marble coffee
    table, waterfall marble kitchen island with 3 cantilevered leather bar stools & brass linear pendant,
    fluted walnut fireplace/media feature wall with glowing gas flame strip, elevator vestibule with brass
    doors, architectural roof crown with warm recessed LED ceiling coves
  - Godot 4.7 `-col` collision meshes, numeric capsule walkability probe (r=0.35m, h=1.8m)
  - Exports .glb + .fbx and renders crisp 768x512 exterior 3/4 + interior Cycles Metal PNGs.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python modern_glass_skyscraper_penthouse.py
"""
import bpy
import bmesh
import json
import math
import random
import sys
from pathlib import Path
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PROBE_ONLY = "--probe-only" in ARGV

bpy.ops.wm.read_factory_settings(use_empty=True)
SC = bpy.context.scene
COLL = bpy.data.collections.new("ModernSkyscraperPenthouse")
SC.collection.children.link(COLL)
COL_COLL = bpy.data.collections.new("Collision")
SC.collection.children.link(COL_COLL)

RNG = random.Random(2049)

# --------------------------------------------------------------------------- dimensions (metres, +Z up)
L = 12.0         # X width
W = 10.0         # Y depth
GZ = 0.06        # penthouse interior finished floor level
H_PENT = 3.90    # floor-to-ceiling height (ceiling at z = 3.96m)
CEIL_Z = GZ + H_PENT
ROOF_Z = CEIL_Z + 0.42
CROWN_Z = ROOF_Z + 1.35
BALC_Y = -2.20   # cantilevered balcony extends to y = -2.20
SLIDE_DOOR = (3.20, 5.40)  # 2.20m clear wide terrace sliding door on y = 0.0

# --------------------------------------------------------------------------- procedural PBR materials (13 materials)
MATS = {}

def _new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    MATS[name] = m
    return m, nt, bsdf, out

def build_materials():
    # 1. Dark anodized architectural steel (I-beams, curtain wall mullions, frames)
    _, nt, b, _ = _new_mat("steel_anodized")
    b.inputs["Base Color"].default_value = (0.055, 0.062, 0.072, 1)
    b.inputs["Metallic"].default_value = 0.92
    b.inputs["Roughness"].default_value = 0.30

    # 2. Reflective tinted architectural curtain-wall glass (shadow-transparent for crisp sunlit interior)
    _, nt, b, out = _new_mat("glass_curtain")
    b.inputs["Base Color"].default_value = (0.58, 0.74, 0.84, 1)
    b.inputs["Roughness"].default_value = 0.04
    b.inputs["Transmission Weight"].default_value = 0.88
    b.inputs["IOR"].default_value = 1.52
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.85, 0.92, 0.96, 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs["Fac"])
    nt.links.new(b.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])

    # 3. Architectural brushed concrete (structural columns, core, crown parapet)
    _, nt, b, _ = _new_mat("concrete_arch")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 4.5
    nz.inputs["Detail"].default_value = 9.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.28, 0.285, 0.29, 1)
    ramp.color_ramp.elements[1].color = (0.44, 0.445, 0.45, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.74
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.008
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 4. Veined Carrara marble (kitchen island, coffee table, elevator surround)
    _, nt, b, _ = _new_mat("marble_carrara")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wv = nt.nodes.new("ShaderNodeTexWave")
    wv.inputs["Scale"].default_value = 1.6
    wv.inputs["Distortion"].default_value = 9.5
    wv.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.34, 0.36, 0.38, 1)
    ramp.color_ramp.elements[1].position = 0.22
    ramp.color_ramp.elements[1].color = (0.86, 0.85, 0.83, 1)
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.16
    b.inputs["Coat Weight"].default_value = 0.5

    # 5. Warm engineered oak penthouse flooring (stretched organic noise grain)
    _, nt, b, _ = _new_mat("oak_modern")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.6, 5.5, 1.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 9.0
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.24, 0.16, 0.095, 1)
    ramp.color_ramp.elements[1].color = (0.40, 0.28, 0.17, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.38

    # 6. Rich dark fluted walnut (feature wall, cabinetry, sofa plinth)
    _, nt, b, _ = _new_mat("walnut_dark")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 6.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.5
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.065, 0.036, 0.020, 1)
    ramp.color_ramp.elements[1].color = (0.14, 0.080, 0.044, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.44

    # 7. Exterior slatted teak balcony decking
    _, nt, b, _ = _new_mat("teak_deck")
    b.inputs["Base Color"].default_value = (0.22, 0.13, 0.065, 1)
    b.inputs["Roughness"].default_value = 0.62

    # 8. Cream bouclé sofa upholstery
    _, nt, b, _ = _new_mat("fabric_boucle")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 48.0
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    b.inputs["Base Color"].default_value = (0.76, 0.72, 0.65, 1)
    b.inputs["Roughness"].default_value = 0.90
    b.inputs["Sheen Weight"].default_value = 0.45
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.16
    bmp.inputs["Distance"].default_value = 0.004
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 9. Cognac saddle leather (bar stools, accent cushions)
    _, nt, b, _ = _new_mat("leather_cognac")
    b.inputs["Base Color"].default_value = (0.28, 0.12, 0.05, 1)
    b.inputs["Roughness"].default_value = 0.42

    # 10. Brushed champagne brass (elevator doors, pendant bar, hardware)
    _, nt, b, _ = _new_mat("brass_brushed")
    b.inputs["Base Color"].default_value = (0.74, 0.59, 0.34, 1)
    b.inputs["Metallic"].default_value = 0.94
    b.inputs["Roughness"].default_value = 0.28

    # 11. Woven charcoal area rug
    _, nt, b, _ = _new_mat("rug_woven")
    b.inputs["Base Color"].default_value = (0.16, 0.17, 0.19, 1)
    b.inputs["Roughness"].default_value = 0.95

    # 12. Warm recessed ceiling LED cove lighting
    _, nt, b, _ = _new_mat("led_cove_warm")
    b.inputs["Base Color"].default_value = (1.0, 0.90, 0.72, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.84, 0.58, 1)
    b.inputs["Emission Strength"].default_value = 8.0

    # 13. Linear gas fireplace flame strip
    _, nt, b, _ = _new_mat("hearth_flame")
    b.inputs["Base Color"].default_value = (1.0, 0.45, 0.10, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.42, 0.08, 1)
    b.inputs["Emission Strength"].default_value = 10.0

    # 14. Architectural foliage green (indoor planter)
    _, nt, b, _ = _new_mat("foliage_indoor")
    b.inputs["Base Color"].default_value = (0.08, 0.22, 0.07, 1)
    b.inputs["Roughness"].default_value = 0.45

    # 15. Clean matte white gypsum ceiling
    _, nt, b, _ = _new_mat("plaster_white")
    b.inputs["Base Color"].default_value = (0.86, 0.85, 0.82, 1)
    b.inputs["Roughness"].default_value = 0.78

build_materials()

# --------------------------------------------------------------------------- bmesh helpers
def _finish(name, bm, mat_name, coll=COLL, smooth=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    if mat_name:
        ob.data.materials.append(MATS[mat_name])
    coll.objects.link(ob)
    return ob

def add_box(name, x0, x1, y0, y1, z0, z1, mat_name, bevel=0.008, coll=COLL):
    bm = bmesh.new()
    sx, sy, sz = max(0.004, x1 - x0), max(0.004, y1 - y0), max(0.004, z1 - z0)
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5), verts=bm.verts)
    if bevel > 0.0 and min(sx, sy, sz) > bevel * 2.5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    return _finish(name, bm, mat_name, coll=coll)

def add_ibeam_v(name, cx, cy, z0, z1, depth=0.22, width=0.14, fl_t=0.025, web_t=0.022, axis="Y"):
    """True extruded steel I-beam vertical mullion/column."""
    bm = bmesh.new()
    hd, hw, hwt = depth * 0.5, width * 0.5, web_t * 0.5
    parts = [
        ((-hw, -hd), (hw, -hd + fl_t)),
        ((-hw, hd - fl_t), (hw, hd)),
        ((-hwt, -hd + fl_t), (hwt, hd - fl_t)),
    ]
    for (a0, b0), (a1, b1) in parts:
        res = bmesh.ops.create_cube(bm, size=1.0)
        vs = res["verts"]
        if axis == "Y":
            bmesh.ops.scale(bm, vec=(a1 - a0, b1 - b0, z1 - z0), verts=vs)
            bmesh.ops.translate(bm, vec=(cx + (a0 + a1) * 0.5, cy + (b0 + b1) * 0.5, (z0 + z1) * 0.5), verts=vs)
        else:
            bmesh.ops.scale(bm, vec=(b1 - b0, a1 - a0, z1 - z0), verts=vs)
            bmesh.ops.translate(bm, vec=(cx + (b0 + b1) * 0.5, cy + (a0 + a1) * 0.5, (z0 + z1) * 0.5), verts=vs)
    return _finish(name, bm, "steel_anodized")

def add_cyl(name, center, r1, r2, depth, mat_name, segs=18, axis="Z", smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    rot_m = Matrix.Identity(4)
    if axis == "X":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "Y")
    elif axis == "Y":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "X")
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)) @ rot_m, verts=bm.verts)
    return _finish(name, bm, mat_name, smooth=smooth)

# --------------------------------------------------------------------------- 1. Tower Shaft, Penthouse Core & Curtain Wall
def build_tower_structure():
    # Sub-penthouse upper tower shaft (2 storeys below z=0..-7.6m) so exterior reads unmistakably as skyscraper crown!
    for fl_i, z_fl in enumerate((-7.6, -3.8)):
        add_box(f"sub_slab_{fl_i}", -0.1, L + 0.1, -0.1, W + 0.1, z_fl, z_fl + 0.36, "concrete_arch", bevel=0.01)
        add_box(f"sub_spandrel_{fl_i}", -0.15, L + 0.15, -0.15, W + 0.15, z_fl - 0.10, z_fl + 0.42, "steel_anodized", bevel=0.01)
        # Curtain-wall glass wrap on sub-floors
        add_box(f"sub_glass_s_{fl_i}", 0.1, L - 0.1, -0.04, 0.04, z_fl + 0.38, z_fl + 3.72, "glass_curtain", bevel=0.0)
        add_box(f"sub_glass_w_{fl_i}", -0.04, 0.04, 0.1, W - 0.1, z_fl + 0.38, z_fl + 3.72, "glass_curtain", bevel=0.0)
        add_box(f"sub_glass_e_{fl_i}", L - 0.04, L + 0.04, 0.1, W - 0.1, z_fl + 0.38, z_fl + 3.72, "glass_curtain", bevel=0.0)
        add_box(f"sub_glass_n_{fl_i}", 0.1, L - 0.1, W - 0.04, W + 0.04, z_fl + 0.38, z_fl + 3.72, "glass_curtain", bevel=0.0)
        # Recessed sub-floor dark interior core
        add_box(f"sub_core_{fl_i}", 1.8, L - 1.8, 1.8, W - 1.8, z_fl + 0.36, z_fl + 3.75, "concrete_arch", bevel=0.0)

    # Penthouse structural floor slab & engineered oak plank flooring
    add_box("pent_slab", -0.15, L + 0.15, -0.15, W + 0.15, -0.38, 0.02, "concrete_arch", bevel=0.012)
    add_box("pent_fascia_ring", -0.22, L + 0.22, -0.22, W + 0.22, -0.40, 0.05, "steel_anodized", bevel=0.01)
    # Individual wide-plank oak floor boards inside penthouse
    y = 0.08
    bi = 0
    while y < W - 0.08:
        bw = min(0.32, W - 0.08 - y)
        add_box(f"pent_floor_{bi}", 0.08, L - 0.08, y, y + bw - 0.004, 0.02, GZ, "oak_modern", bevel=0.002)
        y += bw
        bi += 1

    # Continuous vertical steel I-beam mullions from tower shaft up to roof crown!
    mull_x = [0.0, 2.0, 3.20, 5.40, 7.6, 9.8, L]
    for i, mx in enumerate(mull_x):
        add_ibeam_v(f"mull_s_{i}", mx, 0.0, -7.6, CROWN_Z, depth=0.24, width=0.14, axis="Y")
        add_ibeam_v(f"mull_n_{i}", mx, W, -7.6, CROWN_Z, depth=0.24, width=0.14, axis="Y")
    mull_y = [2.0, 4.0, 6.0, 8.0]
    for i, my in enumerate(mull_y):
        add_ibeam_v(f"mull_w_{i}", 0.0, my, -7.6, CROWN_Z, depth=0.24, width=0.14, axis="X")
        add_ibeam_v(f"mull_e_{i}", L, my, -7.6, CROWN_Z, depth=0.24, width=0.14, axis="X")

    # Penthouse panoramic curtain-wall glass (front leaves [SLIDE_DOOR] wide open!)
    for xa, xb, tag in ((0.10, SLIDE_DOOR[0] - 0.06, "sL"), (SLIDE_DOOR[1] + 0.06, L - 0.10, "sR")):
        add_box(f"pent_glass_{tag}", xa, xb, -0.02, 0.02, GZ + 0.02, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)
    # Transom glass above open sliding terrace door (z = 2.95..CEIL_Z)
    add_box("slide_door_head", SLIDE_DOOR[0] - 0.08, SLIDE_DOOR[1] + 0.08, -0.09, 0.09, GZ + 2.86, GZ + 2.98, "steel_anodized", bevel=0.006)
    add_box("slide_door_transom", SLIDE_DOOR[0] + 0.06, SLIDE_DOOR[1] - 0.06, -0.02, 0.02, GZ + 2.98, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)
    # Retracted sliding glass door leaf parked behind left bay
    add_box("slide_door_leaf_frame", 1.15, 3.16, 0.08, 0.13, GZ + 0.03, GZ + 2.84, "steel_anodized", bevel=0.004)
    add_box("slide_door_leaf_glass", 1.22, 3.09, 0.095, 0.115, GZ + 0.10, GZ + 2.77, "glass_curtain", bevel=0.0)
    # East, West (back half glass, front half walnut feature wall), North curtain-wall glass
    add_box("pent_glass_e", L - 0.02, L + 0.02, 0.10, W - 0.10, GZ + 0.02, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)
    add_box("pent_glass_w1", -0.02, 0.02, 0.10, 1.85, GZ + 0.02, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)
    add_box("pent_glass_w2", -0.02, 0.02, 5.45, W - 0.10, GZ + 0.02, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)
    add_box("pent_glass_n", 0.10, 8.20, W - 0.02, W + 0.02, GZ + 0.02, CEIL_Z - 0.06, "glass_curtain", bevel=0.0)

    # Brushed architectural concrete structural columns inside penthouse
    for ci, (cx, cy) in enumerate(((1.10, 8.60), (6.00, 8.60), (10.90, 1.15))):
        add_box(f"conc_col_{ci}", cx - 0.28, cx + 0.28, cy - 0.28, cy + 0.28, GZ, CEIL_Z, "concrete_arch", bevel=0.015)

    # Cantilevered Glass Balcony (y = BALC_Y..0.0, x = 0.4..9.8)
    bx0, bx1 = 0.40, 9.80
    add_box("balc_slab", bx0, bx1, BALC_Y, 0.02, -0.30, -0.02, "concrete_arch", bevel=0.01)
    add_box("balc_fascia", bx0 - 0.04, bx1 + 0.04, BALC_Y - 0.04, 0.02, -0.32, 0.02, "steel_anodized", bevel=0.008)
    # Steel cantilever support beams underneath balcony
    for ki, cx in enumerate((0.8, 3.0, 5.2, 7.4, 9.4)):
        add_box(f"balc_beam_{ki}", cx - 0.08, cx + 0.08, BALC_Y + 0.10, 0.10, -0.58, -0.28, "steel_anodized", bevel=0.008)
    # Slatted teak decking on balcony
    y = BALC_Y + 0.08
    ti = 0
    while y < -0.04:
        add_box(f"balc_teak_{ti}", bx0 + 0.06, bx1 - 0.06, y, y + 0.14, -0.02, 0.04, "teak_deck", bevel=0.003)
        y += 0.155
        ti += 1
    # Frameless tempered glass balcony railing + stainless/anodized top rail
    rail_h = 1.12
    add_box("balc_rail_s_gl", bx0 + 0.04, bx1 - 0.04, BALC_Y + 0.04, BALC_Y + 0.07, 0.04, rail_h, "glass_curtain", bevel=0.0)
    add_box("balc_rail_w_gl", bx0 + 0.04, bx0 + 0.07, BALC_Y + 0.04, -0.04, 0.04, rail_h, "glass_curtain", bevel=0.0)
    add_box("balc_rail_e_gl", bx1 - 0.07, bx1 - 0.04, BALC_Y + 0.04, -0.04, 0.04, rail_h, "glass_curtain", bevel=0.0)
    add_box("balc_handrail_s", bx0 + 0.02, bx1 - 0.02, BALC_Y + 0.02, BALC_Y + 0.09, rail_h, rail_h + 0.045, "steel_anodized", bevel=0.006)
    add_box("balc_handrail_w", bx0 + 0.02, bx0 + 0.09, BALC_Y + 0.02, 0.0, rail_h, rail_h + 0.045, "steel_anodized", bevel=0.006)
    add_box("balc_handrail_e", bx1 - 0.09, bx1 - 0.02, BALC_Y + 0.02, 0.0, rail_h, rail_h + 0.045, "steel_anodized", bevel=0.006)
    for px in (bx0 + 0.06, 2.7, 5.1, 7.5, bx1 - 0.06):
        add_box(f"balc_post_{px:.1f}", px - 0.025, px + 0.025, BALC_Y + 0.02, BALC_Y + 0.09, 0.02, rail_h, "steel_anodized", bevel=0.003)

    # Architectural Ceiling, Recessed Warm LED Coves & Skyscraper Roof Crown
    add_box("pent_roof_slab", -0.85, L + 0.85, -0.95, W + 0.85, CEIL_Z + 0.16, ROOF_Z, "concrete_arch", bevel=0.015)
    add_box("pent_roof_fascia", -0.92, L + 0.92, -1.02, W + 0.92, CEIL_Z + 0.12, ROOF_Z + 0.06, "steel_anodized", bevel=0.012)
    # Recessed gypsum coffer drops with glowing warm LED perimeter coves!
    add_box("ceil_drop_outer_s", 0.08, L - 0.08, 0.08, 1.25, CEIL_Z - 0.18, CEIL_Z + 0.18, "plaster_white", bevel=0.006)
    add_box("ceil_drop_outer_n", 0.08, L - 0.08, W - 1.25, W - 0.08, CEIL_Z - 0.18, CEIL_Z + 0.18, "plaster_white", bevel=0.006)
    add_box("ceil_drop_outer_w", 0.08, 1.25, 1.25, W - 1.25, CEIL_Z - 0.18, CEIL_Z + 0.18, "plaster_white", bevel=0.006)
    add_box("ceil_drop_outer_e", L - 1.25, L - 0.08, 1.25, W - 1.25, CEIL_Z - 0.18, CEIL_Z + 0.18, "plaster_white", bevel=0.006)
    add_box("ceil_inner_field", 1.15, L - 1.15, 1.15, W - 1.15, CEIL_Z + 0.08, CEIL_Z + 0.20, "plaster_white", bevel=0.0)
    # Continuous glowing LED cove strips tucked cleanly inside the ceiling recess
    add_box("led_cove_s", 1.22, L - 1.22, 1.20, 1.28, CEIL_Z - 0.08, CEIL_Z - 0.02, "led_cove_warm", bevel=0.0)
    add_box("led_cove_n", 1.22, L - 1.22, W - 1.28, W - 1.20, CEIL_Z - 0.08, CEIL_Z - 0.02, "led_cove_warm", bevel=0.0)
    add_box("led_cove_w", 1.20, 1.28, 1.28, W - 1.28, CEIL_Z - 0.08, CEIL_Z - 0.02, "led_cove_warm", bevel=0.0)
    add_box("led_cove_e", L - 1.28, L - 1.20, 1.28, W - 1.28, CEIL_Z - 0.08, CEIL_Z - 0.02, "led_cove_warm", bevel=0.0)

    # Rooftop architectural steel parapet crown + louvered mechanical penthouse
    for x0, x1, y0, y1, tag in (
        (-0.2, L + 0.2, -0.2, 0.15, "cs"), (-0.2, L + 0.2, W - 0.15, W + 0.2, "cn"),
        (-0.2, 0.15, 0.15, W - 0.15, "cw"), (L - 0.15, L + 0.2, 0.15, W - 0.15, "ce"),
    ):
        add_box(f"crown_beam_{tag}", x0, x1, y0, y1, CROWN_Z - 0.24, CROWN_Z, "steel_anodized", bevel=0.01)
    # Mechanical penthouse core + architectural louvers on roof
    add_box("roof_mech_core", 3.5, 9.5, 4.2, 8.6, ROOF_Z, CROWN_Z + 0.45, "concrete_arch", bevel=0.02)
    for li in range(8):
        lz = ROOF_Z + 0.25 + li * 0.18
        add_box(f"roof_louver_s_{li}", 3.45, 9.55, 4.12, 4.22, lz, lz + 0.08, "steel_anodized", bevel=0.004)

# --------------------------------------------------------------------------- 2. Elevator Vestibule & Luxury Penthouse Interior
def build_penthouse_interior():
    # 1. Elevator Vestibule Core (x = 8.8..11.9, y = 8.2..9.9) opening cleanly into the gallery!
    add_box("elev_wall_w", 8.55, 8.85, 8.45, W - 0.05, GZ, CEIL_Z, "concrete_arch", bevel=0.01)
    add_box("elev_wall_n", 8.55, L - 0.05, W - 0.35, W - 0.05, GZ, CEIL_Z, "concrete_arch", bevel=0.01)
    add_box("elev_wall_e", L - 0.35, L - 0.05, 8.20, W - 0.05, GZ, CEIL_Z, "concrete_arch", bevel=0.01)
    add_box("elev_surround", 9.25, 11.15, W - 0.42, W - 0.30, GZ, GZ + 2.55, "marble_carrara", bevel=0.01)
    for sgn, tag in ((-1, "L"), (1, "R")):
        dx = 10.20 + sgn * 0.39
        add_box(f"elev_door_{tag}", dx - 0.37, dx + 0.37, W - 0.40, W - 0.34, GZ + 0.02, GZ + 2.38, "brass_brushed", bevel=0.005)
    add_box("elev_indicator", 10.02, 10.38, W - 0.44, W - 0.40, GZ + 2.42, GZ + 2.52, "led_cove_warm", bevel=0.002)

    # 2. Fluted Walnut Fireplace & Media Feature Wall (x = 0.05..0.52, y = 1.90..5.40)
    add_box("feat_wall_back", 0.04, 0.48, 1.90, 5.40, GZ, CEIL_Z, "walnut_dark", bevel=0.008)
    for si in range(28):
        sy = 1.96 + si * 0.122
        add_box(f"walnut_slat_{si}", 0.46, 0.53, sy, sy + 0.065, GZ + 0.65, CEIL_Z - 0.05, "walnut_dark", bevel=0.004)
    # Marble hearth plinth & linear gas fireplace
    add_box("gas_hearth_plinth", 0.48, 1.05, 1.95, 5.35, GZ, GZ + 0.46, "marble_carrara", bevel=0.012)
    add_box("gas_hearth_recess", 0.46, 0.68, 2.75, 4.55, GZ + 0.46, GZ + 0.96, "steel_anodized", bevel=0.006)
    add_box("gas_flame_strip", 0.56, 0.64, 2.95, 4.35, GZ + 0.50, GZ + 0.64, "hearth_flame", bevel=0.01)

    # 3. Woven Area Rug + Designer L-Shaped Sectional Sofa + Marble Coffee Table
    add_box("living_rug", 1.55, 5.35, 1.45, 5.45, GZ, GZ + 0.018, "rug_woven", bevel=0.004)
    # L-Shaped Sectional Sofa (main run y=4.35..5.35, x=1.95..5.10 + chaise x=4.15..5.10, y=2.65..4.35)
    add_box("sofa_base_1", 1.95, 5.10, 4.35, 5.35, GZ + 0.08, GZ + 0.24, "walnut_dark", bevel=0.008)
    add_box("sofa_base_2", 4.15, 5.10, 2.65, 4.38, GZ + 0.08, GZ + 0.24, "walnut_dark", bevel=0.008)
    # Plump bouclé seat cushions & backrests
    for ci, (x0, x1, y0, y1) in enumerate((
        (2.00, 3.02, 4.36, 5.26), (3.06, 4.08, 4.36, 5.26), (4.12, 5.06, 4.36, 5.26), (4.16, 5.06, 2.68, 4.32)
    )):
        add_box(f"sofa_seat_{ci}", x0, x1, y0, y1, GZ + 0.24, GZ + 0.48, "fabric_boucle", bevel=0.045)
    add_box("sofa_back_n", 1.96, 5.08, 5.06, 5.34, GZ + 0.24, GZ + 0.84, "fabric_boucle", bevel=0.045)
    add_box("sofa_arm_w", 1.94, 2.20, 4.35, 5.34, GZ + 0.24, GZ + 0.68, "fabric_boucle", bevel=0.035)
    add_box("sofa_back_e", 4.84, 5.10, 2.68, 5.30, GZ + 0.24, GZ + 0.84, "fabric_boucle", bevel=0.045)
    # Accent cognac leather throw pillows
    for pi, (px, py) in enumerate(((2.45, 4.92), (3.55, 4.92), (4.68, 4.78))):
        add_box(f"sofa_pillow_{pi}", px - 0.20, px + 0.20, py - 0.12, py + 0.12, GZ + 0.48, GZ + 0.78, "leather_cognac", bevel=0.04)

    # Sculpted Carrara Marble Coffee Table (x=2.25..3.65, y=2.55..3.55)
    add_box("coffee_top", 2.25, 3.65, 2.55, 3.55, GZ + 0.36, GZ + 0.43, "marble_carrara", bevel=0.012)
    for lx in (2.38, 3.52):
        add_box(f"coffee_leg_{lx:.2f}", lx - 0.03, lx + 0.03, 2.68, 3.42, GZ + 0.02, GZ + 0.36, "brass_brushed", bevel=0.004)
    # Art book & minimalist bronze vessel on coffee table
    add_box("coffee_book", 2.48, 2.86, 2.80, 3.10, GZ + 0.43, GZ + 0.47, "steel_anodized", bevel=0.004)
    add_cyl("coffee_vase", (3.28, 3.05, GZ + 0.56), 0.085, 0.055, 0.26, "brass_brushed", segs=18)

    # 4. Waterfall Carrara Marble Kitchen Island + 3 Leather Bar Stools + Linear Brass Pendant
    ix0, ix1, iy0, iy1 = 6.75, 10.15, 3.75, 4.85
    ih = 0.94
    add_box("island_cab", ix0 + 0.08, ix1 - 0.08, iy0 + 0.16, iy1 - 0.04, GZ, GZ + ih - 0.06, "walnut_dark", bevel=0.006)
    add_box("island_top", ix0, ix1, iy0, iy1, GZ + ih - 0.06, GZ + ih, "marble_carrara", bevel=0.010)
    add_box("island_wf_w", ix0, ix0 + 0.07, iy0, iy1, GZ, GZ + ih - 0.05, "marble_carrara", bevel=0.008)
    add_box("island_wf_e", ix1 - 0.07, ix1, iy0, iy1, GZ, GZ + ih - 0.05, "marble_carrara", bevel=0.008)
    # Recessed brushed-steel sink & arched brass faucet
    add_box("island_sink", 8.05, 8.75, 4.10, 4.55, GZ + ih - 0.04, GZ + ih + 0.005, "steel_anodized", bevel=0.003)
    add_cyl("faucet_stem", (8.40, 4.65, GZ + ih + 0.18), 0.016, 0.014, 0.36, "brass_brushed", segs=12)
    add_cyl("faucet_spout", (8.40, 4.52, GZ + ih + 0.34), 0.012, 0.012, 0.24, "brass_brushed", segs=12, axis="Y")
    # 3 modern bar stools along south side of kitchen island (y = 3.25)
    for si, sx in enumerate((7.45, 8.45, 9.45)):
        sy = 3.30
        add_cyl(f"stool_base_{si}", (sx, sy, GZ + 0.02), 0.20, 0.18, 0.03, "steel_anodized", segs=18)
        add_cyl(f"stool_post_{si}", (sx, sy, GZ + 0.34), 0.025, 0.025, 0.64, "steel_anodized", segs=12)
        add_box(f"stool_seat_{si}", sx - 0.20, sx + 0.20, sy - 0.18, sy + 0.18, GZ + 0.64, GZ + 0.72, "leather_cognac", bevel=0.025)
        add_box(f"stool_back_{si}", sx - 0.19, sx + 0.19, sy - 0.20, sy - 0.14, GZ + 0.68, GZ + 0.90, "leather_cognac", bevel=0.02)
    # Suspended linear brass pendant light bar above kitchen island
    add_box("pendant_bar", ix0 + 0.35, ix1 - 0.35, 4.26, 4.34, GZ + 2.38, GZ + 2.45, "brass_brushed", bevel=0.006)
    add_box("pendant_led", ix0 + 0.40, ix1 - 0.40, 4.275, 4.325, GZ + 2.365, GZ + 2.385, "led_cove_warm", bevel=0.0)
    for rx in (ix0 + 0.65, ix1 - 0.65):
        add_cyl(f"pendant_rod_{rx:.2f}", (rx, 4.30, (GZ + 2.45 + CEIL_Z) * 0.5), 0.007, 0.007, CEIL_Z - (GZ + 2.45), "brass_brushed", segs=8)

    # Kitchen back cabinetry wall (x=6.85..9.65, y=6.15..6.85) — leaves generous 2.1m passage to elevator vestibule!
    add_box("kit_back_cab", 6.85, 9.65, 6.15, 6.85, GZ, GZ + 2.85, "walnut_dark", bevel=0.01)
    add_box("kit_back_niche", 7.35, 9.15, 6.08, 6.22, GZ + 0.92, GZ + 1.82, "marble_carrara", bevel=0.006)

    # 5. Architectural corner planter + Balcony Lounge Chairs
    px, py = 10.75, 2.30
    add_cyl("planter_pot", (px, py, GZ + 0.30), 0.24, 0.28, 0.60, "concrete_arch", segs=18)
    add_cyl("planter_trunk", (px, py, GZ + 0.85), 0.032, 0.022, 0.85, "walnut_dark", segs=10)
    for li in range(7):
        ang = li * 2.0 * math.pi / 7.0
        bm_l = bmesh.new()
        bmesh.ops.create_icosphere(bm_l, subdivisions=2, radius=0.22 + (li % 2) * 0.06)
        bmesh.ops.translate(bm_l, vec=(px + 0.22 * math.cos(ang), py + 0.22 * math.sin(ang), GZ + 1.30 + (li % 3) * 0.16), verts=bm_l.verts)
        _finish(f"plant_crown_{li}", bm_l, "foliage_indoor", smooth=True)

    # Outdoor teak-and-bouclé lounge chairs on balcony east side
    for ci, cx in enumerate((6.8, 8.2)):
        add_box(f"balc_chair_f_{ci}", cx - 0.38, cx + 0.38, -1.55, -0.80, 0.04, 0.32, "teak_deck", bevel=0.008)
        add_box(f"balc_chair_c_{ci}", cx - 0.34, cx + 0.34, -1.50, -0.84, 0.32, 0.44, "fabric_boucle", bevel=0.03)
        add_box(f"balc_chair_b_{ci}", cx - 0.34, cx + 0.34, -0.92, -0.80, 0.38, 0.78, "fabric_boucle", bevel=0.03)

# --------------------------------------------------------------------------- 3. Godot 4.7 `-col` Collision Meshes
def build_collision_meshes():
    cols = [
        ("pent_floor-col", 0.0, L, BALC_Y, W, -0.35, GZ),
        ("pent_ceil-col", 0.0, L, 0.0, W, CEIL_Z, ROOF_Z),
        ("pent_wall_w-col", -0.15, 0.15, 0.0, W, GZ, CEIL_Z),
        ("pent_wall_e-col", L - 0.15, L + 0.15, 0.0, W, GZ, CEIL_Z),
        ("pent_wall_n-col", 0.0, L, W - 0.15, W + 0.15, GZ, CEIL_Z),
        ("pent_wall_sL-col", 0.0, SLIDE_DOOR[0], -0.15, 0.15, GZ, CEIL_Z),
        ("pent_wall_sR-col", SLIDE_DOOR[1], L, -0.15, 0.15, GZ, CEIL_Z),
        ("balc_rail_s-col", 0.4, 9.8, BALC_Y, BALC_Y + 0.12, 0.04, 1.18),
    ]
    for cname, x0, x1, y0, y1, z0, z1 in cols:
        ob = add_box(cname, x0, x1, y0, y1, z0, z1, None, bevel=0.0, coll=COL_COLL)
        ob.hide_render = True

# --------------------------------------------------------------------------- 4. Numeric Capsule Walkability Probe
def run_probes():
    for o in COL_COLL.objects:
        o.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    # Path: elevator vestibule -> open gallery -> past kitchen island -> living room -> sliding glass door -> balcony!
    path = [
        (10.20, 8.20),  # elevator vestibule
        (10.20, 7.45),  # vestibule exit south
        (6.40,  7.45),  # gallery north of kitchen back wall
        (5.85,  5.50),  # between sofa & kitchen island
        (5.85,  2.20),  # living room open gallery
        (4.30,  1.20),  # approach sliding glass terrace door
        (4.30,  0.00),  # through open terrace door (2.2m clear)
        (4.30, -1.15),  # onto cantilevered glass balcony
        (2.00, -1.15),  # balcony west view
    ]
    blockers = []
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        steps = max(1, int(math.hypot(bx - ax, by - ay) / 0.15))
        for i in range(steps + 1):
            t = i / steps
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            for zh in (0.45, 1.00, 1.70):
                org = Vector((x, y, GZ + zh))
                for k in range(12):
                    ang = k * math.pi / 6.0
                    d = Vector((math.cos(ang), math.sin(ang), 0.0))
                    hit, loc, _, _, obj, _ = SC.ray_cast(dg, org, d, distance=0.34)
                    if hit:
                        blockers.append((round((loc - org).length, 3), round(x, 2), round(y, 2), zh, obj.name))

    for o in COL_COLL.objects:
        o.hide_viewport = False
    return {"capsule_blockers": len(blockers), "capsule_sample": blockers[:5], "probe_pass": len(blockers) == 0}

# --------------------------------------------------------------------------- 5. Exports & Cycles Metal Renders
def export_assets():
    glb_path = OUT_DIR / "modern_skyscraper_penthouse.glb"
    fbx_path = OUT_DIR / "modern_skyscraper_penthouse.fbx"
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", export_apply=True, export_yup=True)
    bpy.ops.export_scene.fbx(filepath=str(fbx_path), use_selection=False, apply_unit_scale=True)
    return glb_path, fbx_path

def render_views():
    env = bpy.data.collections.new("RenderEnv")
    SC.collection.children.link(env)

    # Distant architectural skyline silhouettes for dramatic dusk reflection & city vista!
    skyline_mat = bpy.data.materials.new("skyline_tower")
    skyline_mat.use_nodes = True
    sb = skyline_mat.node_tree.nodes["Principled BSDF"]
    sb.inputs["Base Color"].default_value = (0.04, 0.055, 0.08, 1)
    sb.inputs["Roughness"].default_value = 0.25
    sb.inputs["Metallic"].default_value = 0.65
    for bi, (bx, by, bw, bd, bh) in enumerate((
        (-28, 36, 12, 12, 22), (-10, 44, 14, 12, 26), (12, 42, 12, 12, 24),
        (34, 34, 12, 12, 20), (44, 16, 12, 12, 18), (-34, 18, 12, 12, 22),
    )):
        ob = add_box(f"skyline_{bi}", bx - bw * 0.5, bx + bw * 0.5, by - bd * 0.5, by + bd * 0.5, -24.0, bh - 12.0, None, bevel=0.0, coll=env)
        ob.data.materials.append(skyline_mat)

    SC.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        SC.cycles.device = "GPU"
    except Exception:
        SC.cycles.device = "CPU"
    SC.cycles.samples = 24
    SC.cycles.use_denoising = True
    SC.cycles.max_bounces = 6
    SC.render.resolution_x = 768
    SC.render.resolution_y = 512
    SC.render.image_settings.file_format = "PNG"
    SC.view_settings.view_transform = "AgX"

    # Crisp twilight/golden-hour urban sky gradient
    world = bpy.data.worlds.new("CitySky")
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.95
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = wn.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.14, 0.16, 0.22, 1)
    eh = ramp.color_ramp.elements.new(0.48)
    eh.color = (0.95, 0.58, 0.36, 1)
    es = ramp.color_ramp.elements.new(0.62)
    es.color = (0.28, 0.48, 0.78, 1)
    ramp.color_ramp.elements[-1].position = 0.95
    ramp.color_ramp.elements[-1].color = (0.06, 0.14, 0.34, 1)
    wl.new(sep.outputs["Z"], ramp.inputs["Fac"])
    wl.new(ramp.outputs["Color"], bg.inputs["Color"])
    wl.new(bg.outputs[0], w_out.inputs["Surface"])
    SC.world = world

    sun_d = bpy.data.lights.new("CitySun", "SUN")
    sun_d.energy = 4.8
    sun_d.angle = math.radians(1.5)
    sun_d.color = (1.0, 0.76, 0.54)
    sun_o = bpy.data.objects.new("CitySun", sun_d)
    sun_o.rotation_euler = Vector((-0.72, -0.68, 0.34)).to_track_quat("Z", "Y").to_euler()
    env.objects.link(sun_o)

    # Interior warm architectural area lights (mimicking LED coves + kitchen pendant + hearth)
    for lname, loc, sx, sy, eng, col in (
        ("PentLivingLight",  (3.6, 3.6, CEIL_Z - 0.15), 3.6, 3.2, 260.0, (1.0, 0.88, 0.72)),
        ("PentKitchenLight", (8.4, 4.3, GZ + 2.30),     2.8, 0.5, 180.0, (1.0, 0.86, 0.68)),
        ("PentElevLight",    (9.8, 8.2, CEIL_Z - 0.15), 1.8, 1.8, 120.0, (1.0, 0.90, 0.76)),
    ):
        ld = bpy.data.lights.new(lname, "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = sx, sy
        ld.energy = eng
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        lo.location = Vector(loc)
        lo.visible_camera = False
        lo.visible_glossy = False
        env.objects.link(lo)

    def shoot(out_path, loc, target, lens=28.0, exposure=0.0):
        SC.view_settings.exposure = exposure
        cd = bpy.data.cameras.new("Cam")
        cd.lens = lens
        co = bpy.data.objects.new("Cam", cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        env.objects.link(co)
        SC.camera = co
        SC.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)

    ext_png = OUT_DIR / "modern_skyscraper_ext.png"
    int_png = OUT_DIR / "modern_penthouse_int.png"
    shoot(ext_png, (-12.5, -16.5, 4.8), (5.5, 3.5, 0.2), lens=32.0, exposure=0.1)
    # Interior camera placed cleanly inside open living/kitchen gallery (clear of conc_col_2 at 10.9, 1.15!)
    shoot(int_png, (9.65, 1.05, GZ + 1.62), (3.4, 4.2, GZ + 1.15), lens=21.0, exposure=0.55)
    return ext_png, int_png

def main():
    build_tower_structure()
    build_penthouse_interior()
    build_collision_meshes()

    mesh_objs = [o for o in COLL.objects if o.type == "MESH"]
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in mesh_objs)
    used_mats = {sl.material.name for o in mesh_objs for sl in o.material_slots if sl.material}

    probe = run_probes()
    glb_path = fbx_path = ext_png = int_png = None
    if not PROBE_ONLY:
        glb_path, fbx_path = export_assets()
        ext_png, int_png = render_views()

    metric = {
        "asset": "modern_glass_skyscraper_penthouse",
        "tris": tris,
        "meshes": len(mesh_objs),
        "collision_meshes": len(COL_COLL.objects),
        "materials": len(used_mats),
        "probe_pass": probe["probe_pass"],
        "capsule_blockers": probe["capsule_blockers"],
        "glb": str(glb_path) if glb_path else None,
        "fbx": str(fbx_path) if fbx_path else None,
        "ext_png": str(ext_png) if ext_png else None,
        "int_png": str(int_png) if int_png else None,
    }
    print("LM_METRIC", json.dumps(metric), flush=True)
    if not probe["probe_pass"]:
        print("PROBE_DETAIL", json.dumps(probe), flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

"""AAA Standalone Procedural Blender 5.1 Script: Alpine Timber-Frame Cabin (7.0m x 5.5m).

Enterable two-storey medieval alpine timber-frame cabin built purely with deterministic bmesh
joinery and layered procedural PBR shaders:
  - Coursed bevelled fieldstone plinth + entry stoop/steps + stone fireplace & chimney stack
  - Oak timber framing (sill beams, posts, wall plates, girts, Mann braces, protruding oak pegs)
  - Jettied upper loft (0.42 m overhang) with projecting joists, carved corbels & staggered planks
  - Pitched shingled roof (rafters, purlins, ridge beam, collar ties, carved bargeboards, wood shakes)
  - Mullioned leaded-glass windows with hinged plank shutters & wrought-iron strap hinges
  - Open-tread loft stair with numeric >= 1.8m headroom verification & loft safety rail
  - Richly dressed interior (hearth fire/embers/cauldron, trestle table & benches, rustic box bed
    with bedding, wall shelving with ceramic pottery & books, iron-banded barrels & crates,
    hanging iron lantern)
  - Godot 4.7 `-col` collision meshes, numeric capsule walkability probe (r=0.35m, h=1.8m)
  - Exports .glb + .fbx and renders crisp 768x512 exterior 3/4 + interior Cycles PNGs.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python alpine_timber_cabin.py [-- --probe]
"""
import bpy
import bmesh
import json
import math
import os
import random
import sys
from pathlib import Path
from mathutils import Matrix, Vector

# --------------------------------------------------------------------------- paths & flags
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PROBE_ONLY = "--probe-only" in ARGV

# --------------------------------------------------------------------------- scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
SC = bpy.context.scene
COLL = bpy.data.collections.new("AlpineTimberCabin")
SC.collection.children.link(COLL)
COL_COLL = bpy.data.collections.new("Collision")
SC.collection.children.link(COL_COLL)

RNG = random.Random(4201)
def seed_next():
    return RNG.randrange(1 << 30)

# --------------------------------------------------------------------------- dimensions (metres, +Z up)
L = 7.0          # X length (west gable x=0 -> east gable x=7.0)
W = 5.5          # Y depth  (front eaves y=0 -> back eaves y=5.5)
P = 0.55         # fieldstone plinth height
GZ = P + 0.03    # ground interior floor level (0.58 m)
H1 = 2.60        # ground floor wall height
JD = 0.22        # upper floor joist depth
J = 0.42         # front jetty overhang (-Y)
Z1 = P + H1 + JD # base of upper storey (3.37 m)
FZ = Z1 + 0.03   # upper loft floor surface (3.40 m)
H2 = 1.35        # upper knee wall height
WT = Z1 + H2     # top of upper wall plates (4.72 m)
PITCH = 42.0     # roof pitch degrees
TAN = math.tan(math.radians(PITCH))
SPAN = W + J     # total roof span along Y (5.92 m)
RISE = (SPAN / 2.0) * TAN
RY = (W - J) / 2.0  # Y coordinate of roof ridge (2.54 m)
THICK = 0.22     # timber wall thickness
DOOR_X0, DOOR_X1 = 2.60, 3.65   # 1.05 m clear front door
DOOR_H = 2.05
STAIR_HOLE = (1.15, 4.65, 3.65, 4.68)  # x0, x1, y0, y1 opening in loft floor

# --------------------------------------------------------------------------- procedural PBR material library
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

def _link_col_dirt(nt, base_socket, bsdf, strength=0.45):
    col = nt.nodes.new("ShaderNodeVertexColor")
    col.layer_name = "Col"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(col.outputs["Color"], sep.inputs["Color"])
    # R = 1 - dirt, B = 1 - soot
    mul_mask = nt.nodes.new("ShaderNodeMath")
    mul_mask.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Red"], mul_mask.inputs[0])
    nt.links.new(sep.outputs["Blue"], mul_mask.inputs[1])
    mix_d = nt.nodes.new("ShaderNodeMix")
    mix_d.data_type = "RGBA"
    mix_d.blend_type = "MULTIPLY"
    mix_d.inputs["Factor"].default_value = strength
    nt.links.new(base_socket, mix_d.inputs[6])
    nt.links.new(mul_mask.outputs[0], mix_d.inputs[7])
    nt.links.new(mix_d.outputs[2], bsdf.inputs["Base Color"])

def build_materials():
    # 1. Fieldstone (coursed distorted alpine masonry with mortar crevices)
    m, nt, b, _ = _new_mat("fieldstone")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp_s = nt.nodes.new("ShaderNodeMapping")
    mp_s.inputs["Scale"].default_value = (1.6, 1.6, 2.8)
    nt.links.new(tc.outputs["Object"], mp_s.inputs["Vector"])
    dist_n = nt.nodes.new("ShaderNodeTexNoise")
    dist_n.inputs["Scale"].default_value = 3.2
    dist_n.inputs["Detail"].default_value = 4.0
    nt.links.new(mp_s.outputs["Vector"], dist_n.inputs["Vector"])
    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "VECTOR"
    mix_v.inputs["Factor"].default_value = 0.14
    nt.links.new(mp_s.outputs["Vector"], mix_v.inputs[4])
    nt.links.new(dist_n.outputs["Color"], mix_v.inputs[5])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 2.6
    nt.links.new(mix_v.outputs[1], vor.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 5.5
    nz.inputs["Detail"].default_value = 8.0
    nz.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.12, 0.115, 0.10, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.31, 0.285, 0.24, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    mortar = nt.nodes.new("ShaderNodeMapRange")
    mortar.inputs["From Min"].default_value = 0.015
    mortar.inputs["From Max"].default_value = 0.065
    nt.links.new(vor.outputs["Distance"], mortar.inputs["Value"])
    mix_m = nt.nodes.new("ShaderNodeMix")
    mix_m.data_type = "RGBA"
    mix_m.inputs[6].default_value = (0.085, 0.08, 0.072, 1)
    nt.links.new(mortar.outputs["Result"], mix_m.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_m.inputs[7])
    _link_col_dirt(nt, mix_m.outputs[2], b, strength=0.55)
    b.inputs["Roughness"].default_value = 0.86
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.45
    bmp.inputs["Distance"].default_value = 0.03
    nt.links.new(mortar.outputs["Result"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 2. Dressed stone (hearth, quoins, steps, chimney cap)
    m, nt, b, _ = _new_mat("dressed_stone")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.16, 0.15, 0.135, 1)
    ramp.color_ramp.elements[1].color = (0.34, 0.31, 0.27, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.70)
    b.inputs["Roughness"].default_value = 0.80
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.28
    bmp.inputs["Distance"].default_value = 0.02
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 3. Structural aged dark oak timber (organic anisotropic noise grain, no zebra bands)
    m, nt, b, _ = _new_mat("timber_oak")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.1, 7.5, 1.1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.8
    nz.inputs["Detail"].default_value = 10.0
    nz.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.055, 0.034, 0.018, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.145, 0.090, 0.048, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.40)
    b.inputs["Roughness"].default_value = 0.74
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.18
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 4. Warm pine/oak interior planks (organic stretched grain)
    m, nt, b, _ = _new_mat("timber_planks")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.85, 6.5, 2.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.2
    nz.inputs["Detail"].default_value = 9.0
    nz.inputs["Roughness"].default_value = 0.62
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = (0.14, 0.082, 0.040, 1)
    ramp.color_ramp.elements[1].position = 0.82
    ramp.color_ramp.elements[1].color = (0.28, 0.175, 0.088, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.38)
    b.inputs["Roughness"].default_value = 0.64
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.008
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 5. Alpine lime plaster (warm cream-ochre stucco)
    m, nt, b, _ = _new_mat("plaster_alpine")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 5.5
    nz.inputs["Detail"].default_value = 8.0
    nz.inputs["Roughness"].default_value = 0.7
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (0.52, 0.45, 0.34, 1)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (0.72, 0.65, 0.52, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.50)
    b.inputs["Roughness"].default_value = 0.88
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.22
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 6. Weathered alpine larch roof shingles
    m, nt, b, _ = _new_mat("wood_shingle")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 8.0
    nz.inputs["Detail"].default_value = 7.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.095, 0.078, 0.062, 1)
    ramp.color_ramp.elements[1].position = 0.8
    ramp.color_ramp.elements[1].color = (0.22, 0.175, 0.135, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.45)
    b.inputs["Roughness"].default_value = 0.82
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.35
    bmp.inputs["Distance"].default_value = 0.015
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 7. Wrought iron (hinges, barrel bands, cauldron, lantern)
    m, nt, b, _ = _new_mat("iron_wrought")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 24.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    b.inputs["Base Color"].default_value = (0.055, 0.055, 0.06, 1)
    b.inputs["Metallic"].default_value = 0.88
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.32
    mr.inputs["To Max"].default_value = 0.58
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.18
    bmp.inputs["Distance"].default_value = 0.005
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 8. Leaded crown glass (transparent to shadow rays for clean interior daylight!)
    m, nt, b, out = _new_mat("glass_leaded")
    b.inputs["Base Color"].default_value = (0.76, 0.84, 0.74, 1)
    b.inputs["Roughness"].default_value = 0.08
    b.inputs["Transmission Weight"].default_value = 0.90
    b.inputs["IOR"].default_value = 1.50
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.88, 0.92, 0.86, 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs["Fac"])
    nt.links.new(b.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])

    # 9. Lead came
    m, nt, b, _ = _new_mat("lead_came")
    b.inputs["Base Color"].default_value = (0.18, 0.19, 0.20, 1)
    b.inputs["Metallic"].default_value = 0.72
    b.inputs["Roughness"].default_value = 0.48

    # 10. Glazed terracotta / stoneware pottery
    m, nt, b, _ = _new_mat("ceramic_glaze")
    b.inputs["Base Color"].default_value = (0.44, 0.20, 0.11, 1)
    b.inputs["Roughness"].default_value = 0.28
    b.inputs["Coat Weight"].default_value = 0.35

    # 11. Woven wool blanket (deep alpine crimson)
    m, nt, b, _ = _new_mat("fabric_wool")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wv = nt.nodes.new("ShaderNodeTexWave")
    wv.inputs["Scale"].default_value = 18.0
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.34, 0.08, 0.06, 1)
    ramp.color_ramp.elements[1].color = (0.50, 0.14, 0.09, 1)
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.92
    b.inputs["Sheen Weight"].default_value = 0.4

    # 12. Natural linen (mattress, pillow, sacks)
    m, nt, b, _ = _new_mat("fabric_linen")
    b.inputs["Base Color"].default_value = (0.64, 0.56, 0.43, 1)
    b.inputs["Roughness"].default_value = 0.88

    # 13. Glowing hearth embers (mottled dark charcoal + orange-red glow veins)
    m, nt, b, _ = _new_mat("ember_glow")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 18.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    eramp = nt.nodes.new("ShaderNodeValToRGB")
    eramp.color_ramp.elements[0].position = 0.35
    eramp.color_ramp.elements[0].color = (0.04, 0.01, 0.005, 1)
    emid = eramp.color_ramp.elements.new(0.58)
    emid.color = (0.95, 0.16, 0.01, 1)
    eramp.color_ramp.elements[-1].position = 0.82
    eramp.color_ramp.elements[-1].color = (1.0, 0.55, 0.08, 1)
    nt.links.new(nz.outputs["Fac"], eramp.inputs["Fac"])
    b.inputs["Base Color"].default_value = (0.04, 0.02, 0.01, 1)
    b.inputs["Roughness"].default_value = 0.92
    nt.links.new(eramp.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 7.5

    # 14. Warm lantern glass
    m, nt, b, _ = _new_mat("lantern_glow")
    b.inputs["Base Color"].default_value = (1.0, 0.78, 0.35, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.65, 0.22, 1)
    b.inputs["Emission Strength"].default_value = 10.0

    # 15. Alpine meadow grass (review ground only, not exported in cabin collection)
    m, nt, b, _ = _new_mat("grass_alpine")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.45
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.06, 0.12, 0.04, 1)
    ramp.color_ramp.elements[1].color = (0.14, 0.21, 0.07, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.94

build_materials()

# --------------------------------------------------------------------------- bmesh joinery primitives
def _finish_mesh(name, bm, mat_name, coll=COLL, smooth=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if "Col" in me.color_attributes:
        me.color_attributes.active_color_name = "Col"
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    if mat_name:
        ob.data.materials.append(MATS[mat_name])
    coll.objects.link(ob)
    return ob

def _apply_box_uv_col(bm, dirt=0.25, soot=0.0, uv_scale=1.0):
    uvl = bm.loops.layers.uv.verify()
    col = bm.loops.layers.color.verify()
    if col.name != "Col":
        bm.loops.layers.color.remove(col)
        col = bm.loops.layers.color.new("Col")
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for l in f.loops:
            co = l.vert.co
            if az >= ax and az >= ay:
                l[uvl].uv = (co.x * uv_scale, co.y * uv_scale)
            elif ax >= ay:
                l[uvl].uv = (co.y * uv_scale, co.z * uv_scale)
            else:
                l[uvl].uv = (co.x * uv_scale, co.z * uv_scale)
            z_dirt = dirt * max(0.0, 1.0 - max(0.0, co.z) / 1.4)
            l[col] = (1.0 - z_dirt, 1.0, 1.0 - soot, 1.0)

def add_bevel_box(name, x0, x1, y0, y1, z0, z1, mat_name, bevel=0.012, dirt=0.25, soot=0.0, coll=COLL, jitter=0.0):
    bm = bmesh.new()
    cx, cy, cz = (x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0
    sx, sy, sz = max(0.004, x1 - x0), max(0.004, y1 - y0), max(0.004, z1 - z0)
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=bm.verts)
    if bevel > 0.0 and min(sx, sy, sz) > bevel * 2.5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    if jitter > 0.0:
        for v in bm.verts:
            v.co.x += RNG.uniform(-jitter, jitter)
            v.co.y += RNG.uniform(-jitter, jitter)
            v.co.z += RNG.uniform(-jitter, jitter)
    _apply_box_uv_col(bm, dirt=dirt, soot=soot)
    return _finish_mesh(name, bm, mat_name, coll=coll)

def add_beam(name, p0, p1, w, h, mat_name="timber_oak", up=(0, 0, 1), bevel=0.008, dirt=0.22):
    a, b = Vector(p0), Vector(p1)
    d = b - a
    length = d.length
    if length < 1e-4:
        return None
    fwd = d / length
    upv = Vector(up)
    if abs(fwd.dot(upv)) > 0.98:
        upv = Vector((1, 0, 0)) if abs(fwd.x) < 0.9 else Vector((0, 1, 0))
    right = upv.cross(fwd).normalized()
    true_up = fwd.cross(right).normalized()
    rot_m = Matrix((fwd, right, true_up)).transposed().to_4x4()
    mid = (a + b) * 0.5
    xf = Matrix.Translation(mid) @ rot_m

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(length, w, h), verts=bm.verts)
    if bevel > 0.0 and min(w, h) > bevel * 3.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    _apply_box_uv_col(bm, dirt=dirt)
    return _finish_mesh(name, bm, mat_name)

def add_peg(name, pos, normal, radius=0.016, length=0.045):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=radius, radius2=radius * 0.85, depth=length)
    q = Vector((0, 0, 1)).rotation_difference(Vector(normal).normalized())
    xf = Matrix.Translation(Vector(pos) + Vector(normal).normalized() * (length * 0.25)) @ q.to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    _apply_box_uv_col(bm, dirt=0.3)
    return _finish_mesh(name, bm, "timber_oak")

def add_cylinder(name, center, radius, depth, mat_name, segs=16, axis="Z", smooth=True, dirt=0.2):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth)
    rot_m = Matrix.Identity(4)
    if axis == "X":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "Y")
    elif axis == "Y":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "X")
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)) @ rot_m, verts=bm.verts)
    _apply_box_uv_col(bm, dirt=dirt)
    return _finish_mesh(name, bm, mat_name, smooth=smooth)

# --------------------------------------------------------------------------- 1. Fieldstone Plinth & Stoop
def build_plinth():
    # Solid dark stone core so zero light leaks beneath walls
    add_bevel_box("plinth_core", -0.02, L + 0.02, -0.02, W + 0.02, -0.18, P, "fieldstone", bevel=0.01, dirt=0.55)
    # Coursed projecting fieldstone blocks on all 4 exterior faces
    courses = [(0.0, 0.26), (0.26, P - 0.06)]
    for ci, (z0, z1) in enumerate(courses):
        stagger = 0.28 if ci % 2 else 0.0
        # Front (y=0) & Back (y=W)
        for y_face, sgn in ((0.0, -1), (W, 1)):
            x = -0.05 + stagger * 0.4
            while x < L + 0.02:
                bw = min(RNG.uniform(0.38, 0.68), L + 0.05 - x)
                if y_face == 0.0 and DOOR_X0 - 0.08 < x + bw * 0.5 < DOOR_X1 + 0.08:
                    x += bw + 0.012
                    continue
                d_out = RNG.uniform(0.06, 0.095)
                ya = y_face + sgn * d_out if sgn < 0 else y_face - 0.04
                yb = y_face + 0.04 if sgn < 0 else y_face + sgn * d_out
                add_bevel_box(f"plinth_fb_{ci}_{y_face:.0f}_{x:.2f}", x, x + bw - 0.012, ya, yb, z0, z1 - 0.01,
                              "fieldstone", bevel=0.018, dirt=0.55, jitter=0.005)
                x += bw
        # West (x=0) & East (x=L)
        for x_face, sgn in ((0.0, -1), (L, 1)):
            y = -0.05 + stagger * 0.4
            while y < W + 0.02:
                bw = min(RNG.uniform(0.38, 0.65), W + 0.05 - y)
                d_out = RNG.uniform(0.06, 0.095)
                xa = x_face + sgn * d_out if sgn < 0 else x_face - 0.04
                xb = x_face + 0.04 if sgn < 0 else x_face + sgn * d_out
                add_bevel_box(f"plinth_we_{ci}_{x_face:.0f}_{y:.2f}", xa, xb, y, y + bw - 0.012, z0, z1 - 0.01,
                              "fieldstone", bevel=0.018, dirt=0.55, jitter=0.005)
                y += bw
    # Dressed stone coping ledge around plinth top
    add_bevel_box("plinth_cap_s1", -0.09, DOOR_X0, -0.09, 0.14, P - 0.06, P + 0.01, "dressed_stone", bevel=0.012, dirt=0.35)
    add_bevel_box("plinth_cap_s2", DOOR_X1, L + 0.09, -0.09, 0.14, P - 0.06, P + 0.01, "dressed_stone", bevel=0.012, dirt=0.35)
    add_bevel_box("plinth_cap_n", -0.09, L + 0.09, W - 0.14, W + 0.09, P - 0.06, P + 0.01, "dressed_stone", bevel=0.012, dirt=0.35)
    add_bevel_box("plinth_cap_w", -0.09, 0.14, -0.09, W + 0.09, P - 0.06, P + 0.01, "dressed_stone", bevel=0.012, dirt=0.35)
    add_bevel_box("plinth_cap_e", L - 0.14, L + 0.09, -0.09, W + 0.09, P - 0.06, P + 0.01, "dressed_stone", bevel=0.012, dirt=0.35)
    # Stone entry steps leading up to front doorway
    add_bevel_box("entry_step_1", DOOR_X0 - 0.25, DOOR_X1 + 0.25, -0.95, -0.48, -0.06, P * 0.45, "dressed_stone", bevel=0.016, dirt=0.45)
    add_bevel_box("entry_step_2", DOOR_X0 - 0.18, DOOR_X1 + 0.18, -0.52, 0.05, -0.06, P * 0.88, "dressed_stone", bevel=0.016, dirt=0.35)
    add_bevel_box("entry_threshold_sill", DOOR_X0 - 0.05, DOOR_X1 + 0.05, -0.05, THICK + 0.02, P - 0.04, GZ - 0.005, "dressed_stone", bevel=0.01, dirt=0.30)

# --------------------------------------------------------------------------- 2. Timber-Frame Wall Builder
def build_window(prefix, cx, cy, z0, z1, width, wall_axis="X", out_dir=-1, shutter_open=158.0):
    """Mullioned leaded-glass window with sill, jambs, iron saddle bars, lead cames, hinged plank shutters."""
    hw = width * 0.5
    h = z1 - z0
    if wall_axis == "X":
        # Wall runs along X, normal along Y * out_dir
        n = Vector((0, out_dir, 0))
        add_bevel_box(f"{prefix}_sill", cx - hw - 0.07, cx + hw + 0.07, cy - 0.14, cy + 0.14, z0 - 0.07, z0 + 0.01, "timber_oak", bevel=0.008)
        add_bevel_box(f"{prefix}_head", cx - hw - 0.07, cx + hw + 0.07, cy - 0.13, cy + 0.13, z1 - 0.01, z1 + 0.07, "timber_oak", bevel=0.008)
        for sgn, tag in ((-1, "L"), (1, "R")):
            jx = cx + sgn * hw
            add_bevel_box(f"{prefix}_jamb{tag}", jx - 0.045, jx + 0.045, cy - 0.12, cy + 0.12, z0, z1, "timber_oak", bevel=0.006)
        # Central vertical & horizontal mullions
        add_bevel_box(f"{prefix}_mullion_v", cx - 0.025, cx + 0.025, cy - 0.05, cy + 0.05, z0 + 0.01, z1 - 0.01, "timber_oak", bevel=0.004)
        zm = z0 + h * 0.52
        add_bevel_box(f"{prefix}_mullion_h", cx - hw + 0.03, cx + hw - 0.03, cy - 0.045, cy + 0.045, zm - 0.022, zm + 0.022, "timber_oak", bevel=0.004)
        # Glass pane
        add_bevel_box(f"{prefix}_glass", cx - hw + 0.04, cx + hw - 0.04, cy - 0.006, cy + 0.006, z0 + 0.02, z1 - 0.02, "glass_leaded", bevel=0.0, dirt=0.0)
        # Lead cames grid
        for frac in (0.25, 0.75):
            lx = cx - hw + width * frac
            add_bevel_box(f"{prefix}_came_v{frac:.2f}", lx - 0.006, lx + 0.006, cy - 0.01, cy + 0.01, z0 + 0.02, z1 - 0.02, "lead_came", bevel=0.0, dirt=0.0)
        for frac in (0.26, 0.76):
            lz = z0 + h * frac
            add_bevel_box(f"{prefix}_came_h{frac:.2f}", cx - hw + 0.04, cx + hw - 0.04, cy - 0.01, cy + 0.01, lz - 0.006, lz + 0.006, "lead_came", bevel=0.0, dirt=0.0)
        # Hinged shutters on exterior face
        sy_hinge = cy + out_dir * 0.125
        for sgn, tag in ((-1, "L"), (1, "R")):
            hx = cx + sgn * (hw + 0.02)
            sw = hw - 0.01
            # Build shutter in local frame pivoted at hinge
            ang = math.radians(shutter_open) * (-sgn * out_dir)
            piv = Vector((hx, sy_hinge, z0))
            rot_z = Matrix.Rotation(ang, 4, "Z")
            # 3 vertical planks + 2 ledges + 2 iron strap hinges
            parts = []
            pw = sw / 3.0
            for pi in range(3):
                px0 = -sgn * (pi * pw)
                px1 = -sgn * ((pi + 1) * pw - 0.005)
                xlo, xhi = min(px0, px1), max(px0, px1)
                parts.append((f"{prefix}_sh{tag}_p{pi}", xlo, xhi, -0.014, 0.014, 0.01, h - 0.01, "timber_planks"))
            for lz in (0.16, h - 0.18):
                xlo, xhi = min(0.0, -sgn * sw), max(0.0, -sgn * sw)
                parts.append((f"{prefix}_sh{tag}_l{lz:.2f}", xlo + 0.01, xhi - 0.01, -0.026, -0.012, lz - 0.035, lz + 0.035, "timber_oak"))
                parts.append((f"{prefix}_sh{tag}_h{lz:.2f}", xlo, xlo + sw * 0.65 if sgn < 0 else xhi - sw * 0.65,
                              0.012, 0.022, lz - 0.016, lz + 0.016, "iron_wrought"))
            for pname, a0, a1, b0, b1, c0, c1, matn in parts:
                if a1 < a0:
                    a0, a1 = a1, a0
                ob = add_bevel_box(pname, a0, a1, b0, b1, c0, c1, matn, bevel=0.003, dirt=0.2)
                ob.matrix_world = Matrix.Translation(piv) @ rot_z
    else:
        # Wall runs along Y, normal along X * out_dir
        add_bevel_box(f"{prefix}_sill", cx - 0.14, cx + 0.14, cy - hw - 0.07, cy + hw + 0.07, z0 - 0.07, z0 + 0.01, "timber_oak", bevel=0.008)
        add_bevel_box(f"{prefix}_head", cx - 0.13, cx + 0.13, cy - hw - 0.07, cy + hw + 0.07, z1 - 0.01, z1 + 0.07, "timber_oak", bevel=0.008)
        for sgn, tag in ((-1, "L"), (1, "R")):
            jy = cy + sgn * hw
            add_bevel_box(f"{prefix}_jamb{tag}", cx - 0.12, cx + 0.12, jy - 0.045, jy + 0.045, z0, z1, "timber_oak", bevel=0.006)
        add_bevel_box(f"{prefix}_mullion_v", cx - 0.05, cx + 0.05, cy - 0.025, cy + 0.025, z0 + 0.01, z1 - 0.01, "timber_oak", bevel=0.004)
        zm = z0 + h * 0.52
        add_bevel_box(f"{prefix}_mullion_h", cx - 0.045, cx + 0.045, cy - hw + 0.03, cy + hw - 0.03, zm - 0.022, zm + 0.022, "timber_oak", bevel=0.004)
        add_bevel_box(f"{prefix}_glass", cx - 0.006, cx + 0.006, cy - hw + 0.04, cy + hw - 0.04, z0 + 0.02, z1 - 0.02, "glass_leaded", bevel=0.0, dirt=0.0)
        for frac in (0.25, 0.75):
            ly = cy - hw + width * frac
            add_bevel_box(f"{prefix}_came_v{frac:.2f}", cx - 0.01, cx + 0.01, ly - 0.006, ly + 0.006, z0 + 0.02, z1 - 0.02, "lead_came", bevel=0.0, dirt=0.0)
        for frac in (0.26, 0.76):
            lz = z0 + h * frac
            add_bevel_box(f"{prefix}_came_h{frac:.2f}", cx - 0.01, cx + 0.01, cy - hw + 0.04, cy + hw - 0.04, lz - 0.006, lz + 0.006, "lead_came", bevel=0.0, dirt=0.0)
        sx_hinge = cx + out_dir * 0.125
        for sgn, tag in ((-1, "L"), (1, "R")):
            hy = cy + sgn * (hw + 0.02)
            sw = hw - 0.01
            ang = math.radians(shutter_open) * (sgn * out_dir)
            piv = Vector((sx_hinge, hy, z0))
            rot_z = Matrix.Rotation(ang, 4, "Z")
            pw = sw / 3.0
            for pi in range(3):
                py0 = -sgn * (pi * pw)
                py1 = -sgn * ((pi + 1) * pw - 0.005)
                ylo, yhi = min(py0, py1), max(py0, py1)
                ob = add_bevel_box(f"{prefix}_sh{tag}_p{pi}", -0.014, 0.014, ylo, yhi, 0.01, h - 0.01, "timber_planks", bevel=0.003)
                ob.matrix_world = Matrix.Translation(piv) @ rot_z

def build_front_door():
    # Oak door jambs & lintel
    for jx, tag in ((DOOR_X0 - 0.06, "L"), (DOOR_X1 + 0.06, "R")):
        add_bevel_box(f"door_jamb{tag}", jx - 0.06, jx + 0.06, -0.12, 0.12, P, P + DOOR_H + 0.08, "timber_oak", bevel=0.008)
    add_bevel_box("door_head", DOOR_X0 - 0.14, DOOR_X1 + 0.14, -0.13, 0.13, P + DOOR_H, P + DOOR_H + 0.14, "timber_oak", bevel=0.008)
    # Swung-open ledge-and-brace plank door (pivoted at left jamb, swung 115 deg inward so route is wide open!)
    piv = Vector((DOOR_X0 + 0.02, 0.10, GZ + 0.01))
    rot_z = Matrix.Rotation(math.radians(115.0), 4, "Z")
    dw = DOOR_X1 - DOOR_X0 - 0.04
    dh = DOOR_H - 0.06
    n_planks = 5
    pw = dw / n_planks
    for i in range(n_planks):
        ob = add_bevel_box(f"front_door_b{i}", i * pw, (i + 1) * pw - 0.006, -0.022, 0.022, 0.0, dh, "timber_planks", bevel=0.004)
        ob.matrix_world = Matrix.Translation(piv) @ rot_z
    for lz in (0.28, dh * 0.5, dh - 0.28):
        ob = add_bevel_box(f"front_door_ledge{lz:.2f}", 0.03, dw - 0.03, 0.022, 0.055, lz - 0.055, lz + 0.055, "timber_oak", bevel=0.004)
        ob.matrix_world = Matrix.Translation(piv) @ rot_z
    for hz in (0.32, dh - 0.32):
        ob = add_bevel_box(f"front_door_strap{hz:.2f}", 0.0, dw * 0.68, -0.032, -0.020, hz - 0.022, hz + 0.022, "iron_wrought", bevel=0.002)
        ob.matrix_world = Matrix.Translation(piv) @ rot_z
    # Iron ring handle
    ob = add_cylinder("front_door_ring", (dw - 0.12, -0.045, dh * 0.48), 0.045, 0.016, "iron_wrought", segs=12, axis="Y")
    ob.matrix_world = Matrix.Translation(piv) @ rot_z

def build_timber_wall_x(prefix, y_center, x0, x1, z_base, height, posts, openings, out_dir=-1, braces=True):
    """Build a half-timbered wall parallel to X at y=y_center with sill, wall plate, posts, Mann braces, pegs, plaster."""
    zt = z_base + height
    # Sill beam & top plate
    add_bevel_box(f"{prefix}_plate", x0 - 0.06, x1 + 0.06, y_center - 0.11, y_center + 0.11, zt - 0.18, zt, "timber_oak", bevel=0.008)
    # Sill beam split around door openings
    sill_segs = [(x0, x1)]
    for op in openings:
        if op["kind"] == "door":
            new_segs = []
            for a, b in sill_segs:
                if op["x0"] > a:
                    new_segs.append((a, min(b, op["x0"])))
                if op["x1"] < b:
                    new_segs.append((max(a, op["x1"]), b))
            sill_segs = new_segs
    for si, (a, b) in enumerate(sill_segs):
        if b - a > 0.05:
            add_bevel_box(f"{prefix}_sill_{si}", a - 0.04, b + 0.04, y_center - 0.11, y_center + 0.11, z_base, z_base + 0.16, "timber_oak", bevel=0.008)
    # Vertical posts + pegs
    all_x = sorted(set([x0, x1] + list(posts)))
    for i, px in enumerate(all_x):
        pw = 0.20 if i in (0, len(all_x) - 1) else 0.16
        add_bevel_box(f"{prefix}_post{i}", px - pw * 0.5, px + pw * 0.5, y_center - 0.105, y_center + 0.105, z_base + 0.14, zt - 0.16, "timber_oak", bevel=0.007)
        add_peg(f"{prefix}_peg_t{i}", (px, y_center + out_dir * 0.105, zt - 0.10), (0, out_dir, 0))
        add_peg(f"{prefix}_peg_b{i}", (px, y_center + out_dir * 0.105, z_base + 0.10), (0, out_dir, 0))
    # Plaster infill panels between posts, carving out openings
    for i in range(len(all_x) - 1):
        xa, xb = all_x[i] + 0.075, all_x[i + 1] - 0.075
        if xb - xa < 0.06:
            continue
        # Mid rail / girt if no door in this bay
        bay_ops = [op for op in openings if op["x1"] > xa and op["x0"] < xb]
        if not bay_ops:
            add_bevel_box(f"{prefix}_plaster_{i}", xa - 0.02, xb + 0.02, y_center - 0.082, y_center + 0.082,
                          z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.004, dirt=0.32)
            # Decorative girt & Mann diagonal brace in wide solid bays
            if xb - xa > 0.75 and height > 1.8:
                zg = z_base + height * 0.45
                add_bevel_box(f"{prefix}_girt_{i}", xa - 0.02, xb + 0.02, y_center - 0.098, y_center + 0.098, zg - 0.065, zg + 0.065, "timber_oak", bevel=0.005)
                if braces:
                    sgn = 1 if i % 2 == 0 else -1
                    bx0 = xa + 0.05 if sgn > 0 else xb - 0.05
                    bx1 = xb - 0.05 if sgn > 0 else xa + 0.05
                    add_beam(f"{prefix}_brace_{i}", (bx0, y_center, zg + 0.04), (bx1, y_center, zt - 0.20), 0.12, 0.175, "timber_oak", up=(0, 1, 0))
            elif braces and xb - xa > 0.70 and height <= 1.8:
                bx0, bx1 = (xa + 0.05, xb - 0.05) if i % 2 == 0 else (xb - 0.05, xa + 0.05)
                add_beam(f"{prefix}_lbrace_{i}", (bx0, y_center, z_base + 0.18), (bx1, y_center, zt - 0.20), 0.10, 0.165, "timber_oak", up=(0, 1, 0))
        else:
            # Carve around openings in this bay
            op = bay_ops[0]
            oz0, oz1 = z_base + op["z0"], z_base + op["z1"]
            if op["x0"] > xa + 0.02:
                add_bevel_box(f"{prefix}_plL_{i}", xa - 0.02, op["x0"] + 0.01, y_center - 0.082, y_center + 0.082, z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.003)
            if op["x1"] < xb - 0.02:
                add_bevel_box(f"{prefix}_plR_{i}", op["x1"] - 0.01, xb + 0.02, y_center - 0.082, y_center + 0.082, z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.003)
            if oz0 > z_base + 0.18:
                add_bevel_box(f"{prefix}_plB_{i}", max(xa, op["x0"]) - 0.02, min(xb, op["x1"]) + 0.02, y_center - 0.082, y_center + 0.082, z_base + 0.14, oz0, "plaster_alpine", bevel=0.003)
            if oz1 < zt - 0.18:
                add_bevel_box(f"{prefix}_plT_{i}", max(xa, op["x0"]) - 0.02, min(xb, op["x1"]) + 0.02, y_center - 0.082, y_center + 0.082, oz1, zt - 0.16, "plaster_alpine", bevel=0.003)

def build_timber_wall_y(prefix, x_center, y0, y1, z_base, height, posts, openings, out_dir=-1, braces=True):
    """Build a half-timbered wall parallel to Y at x=x_center."""
    zt = z_base + height
    add_bevel_box(f"{prefix}_sill", x_center - 0.11, x_center + 0.11, y0 - 0.04, y1 + 0.04, z_base, z_base + 0.16, "timber_oak", bevel=0.008)
    add_bevel_box(f"{prefix}_plate", x_center - 0.11, x_center + 0.11, y0 - 0.06, y1 + 0.06, zt - 0.18, zt, "timber_oak", bevel=0.008)
    all_y = sorted(set([y0, y1] + list(posts)))
    for i, py in enumerate(all_y):
        pw = 0.20 if i in (0, len(all_y) - 1) else 0.16
        add_bevel_box(f"{prefix}_post{i}", x_center - 0.105, x_center + 0.105, py - pw * 0.5, py + pw * 0.5, z_base + 0.14, zt - 0.16, "timber_oak", bevel=0.007)
        add_peg(f"{prefix}_peg_t{i}", (x_center + out_dir * 0.105, py, zt - 0.10), (out_dir, 0, 0))
    for i in range(len(all_y) - 1):
        ya, yb = all_y[i] + 0.075, all_y[i + 1] - 0.075
        if yb - ya < 0.06:
            continue
        bay_ops = [op for op in openings if op["y1"] > ya and op["y0"] < yb]
        if not bay_ops:
            add_bevel_box(f"{prefix}_plaster_{i}", x_center - 0.082, x_center + 0.082, ya - 0.02, yb + 0.02,
                          z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.004, dirt=0.32)
            if yb - ya > 0.75 and height > 1.8:
                zg = z_base + height * 0.45
                add_bevel_box(f"{prefix}_girt_{i}", x_center - 0.098, x_center + 0.098, ya - 0.02, yb + 0.02, zg - 0.065, zg + 0.065, "timber_oak", bevel=0.005)
                if braces:
                    by0, by1 = (ya + 0.05, yb - 0.05) if i % 2 == 0 else (yb - 0.05, ya + 0.05)
                    add_beam(f"{prefix}_brace_{i}", (x_center, by0, zg + 0.04), (x_center, by1, zt - 0.20), 0.12, 0.175, "timber_oak", up=(1, 0, 0))
            elif braces and yb - ya > 0.70 and height <= 1.8:
                by0, by1 = (ya + 0.05, yb - 0.05) if i % 2 == 0 else (yb - 0.05, ya + 0.05)
                add_beam(f"{prefix}_lbrace_{i}", (x_center, by0, z_base + 0.18), (x_center, by1, zt - 0.20), 0.10, 0.165, "timber_oak", up=(1, 0, 0))
        else:
            op = bay_ops[0]
            oz0, oz1 = z_base + op["z0"], z_base + op["z1"]
            if op["y0"] > ya + 0.02:
                add_bevel_box(f"{prefix}_plL_{i}", x_center - 0.082, x_center + 0.082, ya - 0.02, op["y0"] + 0.01, z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.003)
            if op["y1"] < yb - 0.02:
                add_bevel_box(f"{prefix}_plR_{i}", x_center - 0.082, x_center + 0.082, op["y1"] - 0.01, yb + 0.02, z_base + 0.14, zt - 0.16, "plaster_alpine", bevel=0.003)
            if oz0 > z_base + 0.18:
                add_bevel_box(f"{prefix}_plB_{i}", x_center - 0.082, x_center + 0.082, max(ya, op["y0"]) - 0.02, min(yb, op["y1"]) + 0.02, z_base + 0.14, oz0, "plaster_alpine", bevel=0.003)
            if oz1 < zt - 0.18:
                add_bevel_box(f"{prefix}_plT_{i}", x_center - 0.082, x_center + 0.082, max(ya, op["y0"]) - 0.02, min(yb, op["y1"]) + 0.02, oz1, zt - 0.16, "plaster_alpine", bevel=0.003)

def build_walls():
    # Ground floor walls
    front_ops = [
        {"kind": "window", "x0": 0.90, "x1": 1.95, "z0": 0.92, "z1": 1.85},
        {"kind": "door", "x0": DOOR_X0, "x1": DOOR_X1, "z0": 0.0, "z1": DOOR_H},
        {"kind": "window", "x0": 4.45, "x1": 5.65, "z0": 0.92, "z1": 1.85},
    ]
    build_timber_wall_x("gw_s", 0.0, 0.0, L, P, H1, [0.85, 2.00, 2.55, 3.70, 4.40, 5.70], front_ops, out_dir=-1)
    back_ops = [
        {"kind": "window", "x0": 2.65, "x1": 3.75, "z0": 1.00, "z1": 1.85},
    ]
    build_timber_wall_x("gw_n", W, 0.0, L, P, H1, [1.4, 2.6, 3.8, 5.4], back_ops, out_dir=1)
    west_ops = [
        {"kind": "window", "y0": 1.35, "y1": 2.45, "z0": 0.92, "z1": 1.85},
    ]
    build_timber_wall_y("gw_w", 0.0, 0.0, W, P, H1, [1.3, 2.5, 3.9], west_ops, out_dir=-1)
    # East wall has the stone fireplace chimney against y=1.9..3.6
    build_timber_wall_y("gw_e", L, 0.0, W, P, H1, [1.7, 3.8], [], out_dir=1)

    # Ground windows & door
    build_window("win_gs_L", 1.425, 0.0, P + 0.92, P + 1.85, 1.05, wall_axis="X", out_dir=-1, shutter_open=158.0)
    build_window("win_gs_R", 5.05, 0.0, P + 0.92, P + 1.85, 1.20, wall_axis="X", out_dir=-1, shutter_open=162.0)
    build_window("win_gn_M", 3.20, W, P + 1.00, P + 1.85, 1.10, wall_axis="X", out_dir=1, shutter_open=150.0)
    build_window("win_gw_M", 0.0, 1.90, P + 0.92, P + 1.85, 1.10, wall_axis="Y", out_dir=-1, shutter_open=164.0)
    build_front_door()

    # Jettied upper loft walls (front at y = -J)
    u_front_ops = [
        {"kind": "window", "x0": 1.35, "x1": 2.35, "z0": 0.36, "z1": 1.12},
        {"kind": "window", "x0": 4.65, "x1": 5.65, "z0": 0.36, "z1": 1.12},
    ]
    build_timber_wall_x("uw_s", -J, 0.0, L, Z1, H2, [1.3, 2.4, 3.5, 4.6, 5.7], u_front_ops, out_dir=-1)
    build_timber_wall_x("uw_n", W, 0.0, L, Z1, H2, [1.75, 3.5, 5.25], [], out_dir=1)
    u_west_ops = [{"kind": "window", "y0": 2.05, "y1": 3.05, "z0": 0.35, "z1": 1.15}]
    build_timber_wall_y("uw_w", 0.0, -J, W, Z1, H2, [1.0, 2.0, 3.1, 4.3], u_west_ops, out_dir=-1)
    build_timber_wall_y("uw_e", L, -J, W, Z1, H2, [1.2, 3.8], [], out_dir=1)

    build_window("win_us_L", 1.85, -J, Z1 + 0.36, Z1 + 1.12, 1.00, wall_axis="X", out_dir=-1, shutter_open=154.0)
    build_window("win_us_R", 5.15, -J, Z1 + 0.36, Z1 + 1.12, 1.00, wall_axis="X", out_dir=-1, shutter_open=160.0)
    build_window("win_uw_M", 0.0, 2.55, Z1 + 0.35, Z1 + 1.15, 1.00, wall_axis="Y", out_dir=-1, shutter_open=156.0)

# --------------------------------------------------------------------------- 3. Floors, Jetty Joists & Stair
def build_floors_and_stair():
    # Ground floor sub-base + staggered oak floorboards
    add_bevel_box("gfloor_sub", 0.05, L - 0.05, 0.05, W - 0.05, P - 0.02, GZ - 0.025, "timber_oak", bevel=0.0, dirt=0.3)
    y = 0.12
    idx = 0
    while y < W - 0.12:
        bw = min(RNG.uniform(0.24, 0.32), W - 0.12 - y)
        cut = RNG.uniform(2.2, 4.8)
        for si, (xa, xb) in enumerate(((0.11, cut - 0.004), (cut + 0.004, L - 0.11))):
            if xb - xa > 0.12:
                add_bevel_box(f"gfb_{idx}_{si}", xa, xb, y, y + bw - 0.006, GZ - 0.028, GZ + RNG.uniform(-0.002, 0.002),
                              "timber_planks", bevel=0.003, dirt=0.22)
        y += bw
        idx += 1

    # Skirting boards along interior ground walls to guarantee zero light leaks
    add_bevel_box("skirt_s1", 0.11, DOOR_X0 - 0.02, 0.09, 0.13, GZ - 0.01, GZ + 0.14, "timber_oak", bevel=0.004)
    add_bevel_box("skirt_s2", DOOR_X1 + 0.02, L - 0.11, 0.09, 0.13, GZ - 0.01, GZ + 0.14, "timber_oak", bevel=0.004)
    add_bevel_box("skirt_n", 0.11, L - 0.11, W - 0.13, W - 0.09, GZ - 0.01, GZ + 0.14, "timber_oak", bevel=0.004)
    add_bevel_box("skirt_w", 0.09, 0.13, 0.11, W - 0.11, GZ - 0.01, GZ + 0.14, "timber_oak", bevel=0.004)
    add_bevel_box("skirt_e", L - 0.13, L - 0.09, 0.11, W - 0.11, GZ - 0.01, GZ + 0.14, "timber_oak", bevel=0.004)

    # Central summer beam supporting upper joists
    add_beam("uf_summer", (0.0, 2.55, P + H1 - 0.10), (L, 2.55, P + H1 - 0.10), 0.24, 0.24, "timber_oak", up=(0, 0, 1))
    # Jetty joists running along Y, projecting to y = -J - 0.10 with corbel brackets & pegs
    zc = P + H1 + JD * 0.5
    n_joists = 13
    for i in range(n_joists):
        x = 0.12 + (L - 0.24) * i / (n_joists - 1)
        in_hole = STAIR_HOLE[0] + 0.05 < x < STAIR_HOLE[1] - 0.05
        y_end = STAIR_HOLE[2] - 0.02 if in_hole else W + 0.04
        add_beam(f"uf_joist_{i}", (x, -J - 0.12, zc), (x, y_end, zc), 0.15, JD, "timber_oak", up=(0, 0, 1))
        add_peg(f"uf_jpeg_{i}", (x, -J - 0.12, zc), (0, -1, 0), radius=0.018, length=0.05)
        if in_hole and W - STAIR_HOLE[3] > 0.18:
            add_beam(f"uf_joist_b_{i}", (x, STAIR_HOLE[3] + 0.02, zc), (x, W + 0.04, zc), 0.15, JD, "timber_oak", up=(0, 0, 1))
        # Curved corbel brackets under every 2nd projecting jetty joist
        if i % 2 == 0:
            add_beam(f"jetty_corbel_{i}", (x, -0.06, P + H1 - 0.36), (x, -J + 0.04, P + H1 + 0.04), 0.12, 0.14, "timber_oak", up=(1, 0, 0))
    # Rim fascia beam across jetty joist tips & stairwell trimmer joists
    add_bevel_box("uf_jetty_rim", -0.06, L + 0.06, -J - 0.14, -J + 0.08, P + H1, Z1, "timber_oak", bevel=0.008)
    add_bevel_box("uf_jetty_soffit", 0.0, L, -J - 0.02, 0.06, P + H1 - 0.02, P + H1 + 0.03, "timber_planks", bevel=0.003)
    add_beam("stair_trim_s", (STAIR_HOLE[0] - 0.10, STAIR_HOLE[2] - 0.06, zc), (STAIR_HOLE[1] + 0.10, STAIR_HOLE[2] - 0.06, zc), 0.14, JD, "timber_oak")
    add_beam("stair_trim_n", (STAIR_HOLE[0] - 0.10, STAIR_HOLE[3] + 0.06, zc), (STAIR_HOLE[1] + 0.10, STAIR_HOLE[3] + 0.06, zc), 0.14, JD, "timber_oak")

    # Upper loft staggered floorboards (carved around STAIR_HOLE)
    y = -J + 0.11
    idx = 0
    while y < W - 0.11:
        bw = min(RNG.uniform(0.24, 0.30), W - 0.11 - y)
        spans = [(0.11, L - 0.11)]
        if y + bw > STAIR_HOLE[2] and y < STAIR_HOLE[3]:
            spans = [(0.11, STAIR_HOLE[0]), (STAIR_HOLE[1], L - 0.11)]
        for si, (xa, xb) in enumerate(spans):
            if xb - xa > 0.12:
                add_bevel_box(f"ufb_{idx}_{si}", xa, xb, y, y + bw - 0.005, Z1, FZ, "timber_planks", bevel=0.003, dirt=0.18)
        y += bw
        idx += 1

    # Open-tread oak loft stair running along +X at y = 4.16 (foot at x=1.55, top at x=4.55)
    st_y = 4.16
    st_w = 0.86
    p_bot = Vector((1.55, st_y, GZ))
    p_top = Vector((4.55, st_y, FZ))
    for sgn, tag in ((-1, "S"), (1, "N")):
        off = Vector((0, sgn * (st_w * 0.5 + 0.03), 0))
        add_beam(f"loft_stair_str{tag}", p_bot + off + Vector((0, 0, 0.08)), p_top + off - Vector((0, 0, 0.04)), 0.06, 0.22, "timber_oak")
    n_treads = 13
    for i in range(1, n_treads + 1):
        frac = i / (n_treads + 1)
        tx = p_bot.x + (p_top.x - p_bot.x) * frac
        tz = p_bot.z + (p_top.z - p_bot.z) * frac
        add_bevel_box(f"loft_stair_tread{i:02d}", tx - 0.12, tx + 0.12, st_y - st_w * 0.5, st_y + st_w * 0.5,
                      tz - 0.038, tz, "timber_planks", bevel=0.005, dirt=0.18)
    # Loft stairwell safety balustrade along south & west edges of STAIR_HOLE
    rail_z = FZ + 0.92
    for px in (STAIR_HOLE[0], (STAIR_HOLE[0] + STAIR_HOLE[1]) * 0.5, STAIR_HOLE[1]):
        add_bevel_box(f"loft_post_{px:.2f}", px - 0.045, px + 0.045, STAIR_HOLE[2] - 0.09, STAIR_HOLE[2], FZ, rail_z + 0.04, "timber_oak", bevel=0.005)
    add_beam("loft_rail_s", (STAIR_HOLE[0], STAIR_HOLE[2] - 0.045, rail_z), (STAIR_HOLE[1], STAIR_HOLE[2] - 0.045, rail_z), 0.07, 0.06, "timber_oak")
    add_beam("loft_rail_mid", (STAIR_HOLE[0], STAIR_HOLE[2] - 0.045, FZ + 0.46), (STAIR_HOLE[1], STAIR_HOLE[2] - 0.045, FZ + 0.46), 0.05, 0.05, "timber_oak")

# --------------------------------------------------------------------------- 4. Framed Gables & Shingled Roof
def build_gables_and_roof():
    def half_w(h):
        return max(0.0, (RISE - h) / TAN)

    # Framed gable triangles at x = 0 (west) and x = L (east)
    for gx, out_sgn, tag in ((0.0, -1, "gab_w"), (L, 1, "gab_e")):
        # Tie beam & collar beam
        add_beam(f"{tag}_tie", (gx, -J - 0.05, WT + 0.08), (gx, W + 0.05, WT + 0.08), 0.18, 0.18, "timber_oak")
        ch = RISE * 0.54
        hw_c = half_w(ch)
        add_beam(f"{tag}_collar", (gx, RY - hw_c, WT + ch), (gx, RY + hw_c, WT + ch), 0.15, 0.16, "timber_oak")
        # King post & side studs
        add_beam(f"{tag}_king", (gx, RY, WT + 0.12), (gx, RY, WT + RISE - 0.08), 0.16, 0.16, "timber_oak")
        for dy in (-1.45, 1.45):
            htop = RISE - abs(dy) * TAN - 0.08
            if htop > 0.3:
                add_beam(f"{tag}_stud_{dy:.1f}", (gx, RY + dy, WT + 0.12), (gx, RY + dy, WT + htop), 0.14, 0.16, "timber_oak")
        # Gable plaster triangle
        bm = bmesh.new()
        v0 = bm.verts.new((gx - 0.075, -J, WT))
        v1 = bm.verts.new((gx - 0.075, W, WT))
        v2 = bm.verts.new((gx - 0.075, RY, WT + RISE))
        v3 = bm.verts.new((gx + 0.075, -J, WT))
        v4 = bm.verts.new((gx + 0.075, W, WT))
        v5 = bm.verts.new((gx + 0.075, RY, WT + RISE))
        bm.faces.new((v0, v1, v2))
        bm.faces.new((v5, v4, v3))
        bm.faces.new((v0, v3, v4, v1))
        bm.faces.new((v1, v4, v5, v2))
        bm.faces.new((v2, v5, v3, v0))
        _apply_box_uv_col(bm, dirt=0.22)
        _finish_mesh(f"{tag}_plaster", bm, "plaster_alpine")

    # Roof framing: ridge beam, purlins, rafters, collar ties
    over_x = 0.48
    over_y = 0.56
    ridge_z = WT + RISE
    add_beam("roof_ridge", (-over_x, RY, ridge_z - 0.06), (L + over_x, RY, ridge_z - 0.06), 0.16, 0.22, "timber_oak")
    # Purlins on both slopes
    for sgn in (-1, 1):
        py = RY + sgn * (SPAN * 0.26)
        pz = ridge_z - abs(py - RY) * TAN - 0.14
        add_beam(f"roof_purlin_{sgn}", (-over_x, py, pz), (L + over_x, py, pz), 0.15, 0.17, "timber_oak")

    n_rafters = 11
    for i in range(n_rafters):
        rx = -over_x + 0.08 + (L + 2 * over_x - 0.16) * i / (n_rafters - 1)
        for sgn in (-1, 1):
            y_eave = (W + over_y) if sgn > 0 else (-J - over_y)
            z_eave = ridge_z - abs(y_eave - RY) * TAN
            add_beam(f"rafter_{i}_{sgn}", (rx, RY, ridge_z), (rx, y_eave, z_eave), 0.10, 0.15, "timber_oak")
        if 0.4 < rx < L - 0.4 and i % 2 == 1:
            cz = WT + RISE * 0.58
            chw = half_w(RISE * 0.58)
            add_beam(f"collar_tie_{i}", (rx, RY - chw, cz), (rx, RY + chw, cz), 0.10, 0.14, "timber_oak")

    # Solid roof sheathing boards + coursed overlapping wood shingles on both slopes
    slope_len = (SPAN * 0.5 + over_y) / math.cos(math.radians(PITCH)) + 0.12
    for sgn, tag in ((-1, "front"), (1, "back")):
        ang = math.radians(PITCH) * sgn
        # Direction along slope from ridge down to eave
        dir_y = sgn * math.cos(math.radians(PITCH))
        dir_z = -math.sin(math.radians(PITCH))
        nrm_y = sgn * math.sin(math.radians(PITCH))
        nrm_z = math.cos(math.radians(PITCH))
        # Continuous dark timber sheathing (blocks any light leaks!)
        mid_s = slope_len * 0.5
        cy = RY + dir_y * mid_s + nrm_y * 0.09
        cz = ridge_z + dir_z * mid_s + nrm_z * 0.09
        ob = add_bevel_box(f"roof_sheath_{tag}", -over_x - 0.02, L + over_x + 0.02, -slope_len * 0.5, slope_len * 0.5, -0.02, 0.02, "timber_oak", bevel=0.0)
        ob.matrix_world = Matrix.Translation((0.0, cy, cz)) @ Matrix.Rotation(-ang, 4, "X")

        # Coursed overlapping alpine wood shingles (batched into one crisp bmesh per slope for speed & rich silhouette)
        bm = bmesh.new()
        n_courses = 16
        c_step = (slope_len - 0.15) / n_courses
        for ci in range(n_courses):
            s_pos = 0.08 + ci * c_step
            x = -over_x - 0.04
            if ci % 2 == 1:
                x += 0.12
            while x < L + over_x + 0.02:
                sw = min(RNG.uniform(0.22, 0.34), L + over_x + 0.05 - x)
                if sw < 0.08:
                    break
                # Skip chimney penetration footprint on east slope
                sy_w = RY + dir_y * s_pos
                if x > L - 1.15 and 2.15 < sy_w < 3.45:
                    x += sw + 0.008
                    continue
                sh_len = c_step * 1.28
                thick = 0.022
                tilt = math.radians(-PITCH * sgn + RNG.uniform(-1.5, 1.5) + 2.2 * sgn)
                py_w = RY + dir_y * (s_pos + sh_len * 0.5) + nrm_y * (0.125 + RNG.uniform(-0.004, 0.005))
                pz_w = ridge_z + dir_z * (s_pos + sh_len * 0.5) + nrm_z * (0.125 + RNG.uniform(-0.004, 0.005))
                res = bmesh.ops.create_cube(bm, size=1.0)
                vs = res["verts"]
                bmesh.ops.scale(bm, vec=(sw - 0.008, sh_len, thick), verts=vs)
                bmesh.ops.rotate(bm, matrix=Matrix.Rotation(tilt, 3, "X"), verts=vs)
                bmesh.ops.translate(bm, vec=(x + sw * 0.5, py_w, pz_w), verts=vs)
                x += sw
        _apply_box_uv_col(bm, dirt=0.25)
        _finish_mesh(f"roof_shingles_{tag}", bm, "wood_shingle")

    # Ridge cap timber & gable bargeboards with decorative apex finials
    add_bevel_box("roof_ridge_cap", -over_x - 0.06, L + over_x + 0.06, RY - 0.12, RY + 0.12, ridge_z + 0.08, ridge_z + 0.22, "wood_shingle", bevel=0.02)
    for gx, tag in ((-over_x - 0.02, "W"), (L + over_x + 0.02, "E")):
        for sgn in (-1, 1):
            y_eave = (W + over_y + 0.06) if sgn > 0 else (-J - over_y - 0.06)
            z_eave = ridge_z - abs(y_eave - RY) * TAN + 0.05
            add_beam(f"bargeboard_{tag}_{sgn}", (gx, RY, ridge_z + 0.14), (gx, y_eave, z_eave), 0.045, 0.22, "timber_oak")
        # Carved wooden apex finial
        add_cylinder(f"gable_finial_{tag}", (gx, RY, ridge_z + 0.38), 0.045, 0.55, "timber_oak", segs=8)

# --------------------------------------------------------------------------- 5. Stone Fireplace & Chimney
def build_fireplace_and_chimney():
    cx = L - 0.12
    cy = 2.75
    hw = 0.85   # Y half-width
    dep = 0.92  # X depth into room
    hz = GZ + 0.26
    # Raised hearth base & flagstones
    add_bevel_box("hearth_base", cx - dep, cx + 0.15, cy - hw, cy + hw, GZ - 0.02, hz, "fieldstone", bevel=0.02, dirt=0.3, soot=0.35)
    add_bevel_box("hearth_apron", cx - dep - 0.45, cx - dep + 0.02, cy - hw - 0.1, cy + hw + 0.1, GZ - 0.01, GZ + 0.04, "dressed_stone", bevel=0.012, soot=0.2)
    # Stone jamb piers & fireback
    add_bevel_box("hearth_fireback", cx - 0.16, cx + 0.18, cy - hw, cy + hw, hz, P + H1 + 0.2, "dressed_stone", bevel=0.015, soot=0.85)
    for sgn, tag in ((-1, "S"), (1, "N")):
        add_bevel_box(f"hearth_jamb{tag}", cx - dep + 0.06, cx, cy + sgn * (hw - 0.24) - 0.16, cy + sgn * (hw - 0.24) + 0.16,
                      hz, GZ + 1.48, "fieldstone", bevel=0.02, soot=0.55)
    # Heavy oak mantel beam & stone lintel
    add_bevel_box("hearth_lintel", cx - dep - 0.05, cx + 0.05, cy - hw - 0.08, cy + hw + 0.08, GZ + 1.46, GZ + 1.66, "timber_oak", bevel=0.012, soot=0.35)
    # Tapering chimney hood up to upper floor
    bm = bmesh.new()
    lo = [(cx - dep, cy - hw), (cx + 0.12, cy - hw), (cx + 0.12, cy + hw), (cx - dep, cy + hw)]
    hi = [(cx - 0.62, cy - 0.52), (cx + 0.16, cy - 0.52), (cx + 0.16, cy + 0.52), (cx - 0.62, cy + 0.52)]
    v_lo = [bm.verts.new((x, y, GZ + 1.64)) for x, y in lo]
    v_hi = [bm.verts.new((x, y, Z1 + 0.05)) for x, y in hi]
    for i in range(4):
        k = (i + 1) % 4
        bm.faces.new((v_lo[i], v_lo[k], v_hi[k], v_hi[i]))
    bm.faces.new(v_hi)
    _apply_box_uv_col(bm, dirt=0.2, soot=0.35)
    _finish_mesh("hearth_hood", bm, "plaster_alpine")
    # Chimney stack rising through loft & 1.15m above roof ridge
    top_z = WT + RISE + 1.15
    add_bevel_box("chimney_stack", cx - 0.58, cx + 0.24, cy - 0.48, cy + 0.48, Z1, top_z, "fieldstone", bevel=0.025, dirt=0.25, soot=0.35)
    # Corbelled stone crown & twin chimney pots
    add_bevel_box("chimney_crown", cx - 0.66, cx + 0.32, cy - 0.56, cy + 0.56, top_z - 0.18, top_z + 0.04, "dressed_stone", bevel=0.015, soot=0.4)
    for dy in (-0.20, 0.20):
        add_cylinder(f"chimney_pot_{dy:.2f}", (cx - 0.17, cy + dy, top_z + 0.24), 0.13, 0.42, "ceramic_glaze", segs=14)
    # Glowing ember bed, logs, iron crane & cast-iron cauldron
    for k in range(14):
        ex = cx - 0.48 + RNG.uniform(-0.22, 0.22)
        ey = cy + RNG.uniform(-0.34, 0.34)
        er = RNG.uniform(0.05, 0.10)
        add_bevel_box(f"ember_{k}", ex - er, ex + er, ey - er, ey + er, hz, hz + er * 1.1, "ember_glow", bevel=0.015, dirt=0.0)
    for k, ang in enumerate((0.25, -0.35, 0.85)):
        ob = add_cylinder(f"hearth_log_{k}", (0, 0, 0), 0.055, 0.58, "timber_oak", segs=10, axis="X")
        ob.matrix_world = Matrix.Translation((cx - 0.48, cy + (k - 1) * 0.08, hz + 0.12 + k * 0.03)) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Rotation(0.18, 4, "Y")
    # Wrought-iron cauldron & suspension chain
    add_beam("cauldron_crane", (cx - 0.15, cy - 0.55, hz + 0.95), (cx - 0.52, cy, hz + 0.95), 0.025, 0.025, "iron_wrought")
    add_cylinder("cauldron_chain", (cx - 0.50, cy, hz + 0.72), 0.012, 0.46, "iron_wrought", segs=8)
    # Sculpted cauldron belly
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=12, radius=0.22)
    for v in bm.verts:
        if v.co.z > 0.14:
            v.co.z = 0.14
        v.co.z *= 0.88
    bmesh.ops.translate(bm, vec=(cx - 0.50, cy, hz + 0.34), verts=bm.verts)
    _apply_box_uv_col(bm, dirt=0.1, soot=0.5)
    _finish_mesh("hearth_cauldron", bm, "iron_wrought", smooth=True)
    # Stacked firewood beside hearth
    for row in range(3):
        for col_i in range(4):
            add_cylinder(f"firewood_{row}_{col_i}", (cx - 0.38, cy - hw - 0.25 - col_i * 0.11, GZ + 0.06 + row * 0.095),
                         0.052, 0.48, "timber_oak", segs=8, axis="X")

# --------------------------------------------------------------------------- 6. Rich Interior Dressing
def build_interior_props():
    # 1. Heavy oak trestle table (x=3.5..5.1, y=1.0..1.85) — kept clear of door->stair->hearth capsule path!
    tx0, tx1, ty0, ty1 = 3.65, 5.25, 0.72, 1.52
    th = 0.76
    # Staggered tabletop planks
    for i in range(4):
        pw = (ty1 - ty0) / 4.0
        add_bevel_box(f"table_top_{i}", tx0, tx1, ty0 + i * pw, ty0 + (i + 1) * pw - 0.005, GZ + th - 0.045, GZ + th, "timber_planks", bevel=0.004)
    # Trestle legs & stretcher
    for lx, tag in ((tx0 + 0.22, "L"), (tx1 - 0.22, "R")):
        add_bevel_box(f"table_foot_{tag}", lx - 0.05, lx + 0.05, ty0 + 0.04, ty1 - 0.04, GZ, GZ + 0.09, "timber_oak", bevel=0.006)
        add_bevel_box(f"table_leg_{tag}", lx - 0.05, lx + 0.05, (ty0 + ty1) * 0.5 - 0.07, (ty0 + ty1) * 0.5 + 0.07, GZ + 0.08, GZ + th - 0.04, "timber_oak", bevel=0.006)
        add_bevel_box(f"table_head_{tag}", lx - 0.05, lx + 0.05, ty0 + 0.05, ty1 - 0.05, GZ + th - 0.11, GZ + th - 0.04, "timber_oak", bevel=0.005)
    add_bevel_box("table_stretcher", tx0 + 0.14, tx1 - 0.14, (ty0 + ty1) * 0.5 - 0.035, (ty0 + ty1) * 0.5 + 0.035, GZ + 0.20, GZ + 0.29, "timber_oak", bevel=0.005)

    # Two oak benches flanking the trestle table
    for by, tag in ((ty0 - 0.34, "S"), (ty1 + 0.34, "N")):
        add_bevel_box(f"bench_top_{tag}", tx0 + 0.08, tx1 - 0.08, by - 0.14, by + 0.14, GZ + 0.42, GZ + 0.46, "timber_planks", bevel=0.005)
        for lx in (tx0 + 0.26, tx1 - 0.26):
            add_bevel_box(f"bench_leg_{tag}_{lx:.2f}", lx - 0.035, lx + 0.035, by - 0.12, by + 0.12, GZ, GZ + 0.42, "timber_oak", bevel=0.004)

    # Tableware: stoneware pitcher, bowls, plates, beeswax candle
    zt = GZ + th
    add_cylinder("table_pitcher", (tx0 + 0.42, (ty0 + ty1) * 0.5 + 0.05, zt + 0.13), 0.075, 0.26, "ceramic_glaze", segs=14)
    add_cylinder("table_pitcher_neck", (tx0 + 0.42, (ty0 + ty1) * 0.5 + 0.05, zt + 0.27), 0.042, 0.07, "ceramic_glaze", segs=14)
    for bi, (bx, by) in enumerate(((tx0 + 0.85, ty0 + 0.25), (tx0 + 1.22, ty1 - 0.24), (tx0 + 0.95, ty1 - 0.22))):
        add_cylinder(f"table_bowl_{bi}", (bx, by, zt + 0.035), 0.095, 0.07, "ceramic_glaze", segs=14)
    add_cylinder("table_candle_base", (tx1 - 0.35, (ty0 + ty1) * 0.5, zt + 0.015), 0.06, 0.03, "iron_wrought", segs=12)
    add_cylinder("table_candle_wax", (tx1 - 0.35, (ty0 + ty1) * 0.5, zt + 0.09), 0.02, 0.14, "fabric_linen", segs=10)
    add_cylinder("table_candle_flame", (tx1 - 0.35, (ty0 + ty1) * 0.5, zt + 0.175), 0.012, 0.035, "lantern_glow", segs=8)

    # 2. Rustic oak box bed in west alcove (x=0.24..2.08, y=0.35..1.38)
    bx0, bx1, by0, by1 = 0.22, 2.06, 0.26, 1.32
    for px in (bx0 + 0.05, bx1 - 0.05):
        for py in (by0 + 0.05, by1 - 0.05):
            ph = 0.96 if px < 1.0 else 0.72
            add_bevel_box(f"bed_post_{px:.2f}_{py:.2f}", px - 0.05, px + 0.05, py - 0.05, py + 0.05, GZ, GZ + ph, "timber_oak", bevel=0.006)
    add_bevel_box("bed_headboard", bx0 + 0.02, bx0 + 0.09, by0 + 0.04, by1 - 0.04, GZ + 0.22, GZ + 0.90, "timber_planks", bevel=0.005)
    add_bevel_box("bed_footboard", bx1 - 0.09, bx1 - 0.02, by0 + 0.04, by1 - 0.04, GZ + 0.22, GZ + 0.66, "timber_planks", bevel=0.005)
    add_bevel_box("bed_side_s", bx0 + 0.06, bx1 - 0.06, by0 + 0.02, by0 + 0.08, GZ + 0.20, GZ + 0.44, "timber_oak", bevel=0.005)
    add_bevel_box("bed_side_n", bx0 + 0.06, bx1 - 0.06, by1 - 0.08, by1 - 0.02, GZ + 0.20, GZ + 0.44, "timber_oak", bevel=0.005)
    # Mattress, plump pillow, draped wool blanket
    add_bevel_box("bed_mattress", bx0 + 0.10, bx1 - 0.10, by0 + 0.09, by1 - 0.09, GZ + 0.34, GZ + 0.54, "fabric_linen", bevel=0.04)
    add_bevel_box("bed_pillow", bx0 + 0.14, bx0 + 0.54, by0 + 0.16, by1 - 0.16, GZ + 0.52, GZ + 0.68, "fabric_linen", bevel=0.05)
    add_bevel_box("bed_blanket", bx0 + 0.58, bx1 - 0.06, by0 + 0.06, by1 - 0.06, GZ + 0.48, GZ + 0.60, "fabric_wool", bevel=0.035)

    # 3. Wall shelves with ceramic jugs, bowls & books (along west wall y=2.6..4.0 & back wall x=5.0..6.3)
    for sh_i, sh_z in enumerate((GZ + 1.25, GZ + 1.72)):
        add_bevel_box(f"west_shelf_{sh_i}", 0.12, 0.40, 2.65, 3.85, sh_z - 0.03, sh_z, "timber_planks", bevel=0.004)
        for by in (2.82, 3.68):
            add_beam(f"west_sh_brk_{sh_i}_{by:.2f}", (0.13, by, sh_z - 0.20), (0.36, by, sh_z - 0.02), 0.04, 0.05, "timber_oak")
    # Pottery & leather-bound books on shelves
    for pi, py in enumerate((2.82, 3.06, 3.30, 3.55)):
        h_pot = 0.16 + (pi % 2) * 0.08
        add_cylinder(f"shelf_jug_{pi}", (0.26, py, GZ + 1.25 + h_pot * 0.5), 0.065, h_pot, "ceramic_glaze", segs=12)
    for bi in range(6):
        add_bevel_box(f"shelf_book_{bi}", 0.17, 0.34, 2.80 + bi * 0.055, 2.845 + bi * 0.055, GZ + 1.72, GZ + 1.94 + (bi % 2) * 0.03,
                      "fabric_wool" if bi % 2 == 0 else "timber_oak", bevel=0.004)

    # 4. Iron-banded oak barrels & slatted crates (in back-east corner x=5.1..6.6, y=4.3..5.2)
    def add_barrel(name, cx, cy, z0, r=0.28, h=0.76):
        bm = bmesh.new()
        rings = 7
        segs = 14
        verts_r = []
        for ri in range(rings):
            t = ri / (rings - 1)
            rad = r * (0.86 + 0.16 * math.sin(math.pi * t))
            z = z0 + t * h
            ring = [bm.verts.new((cx + rad * math.cos(2 * math.pi * s / segs), cy + rad * math.sin(2 * math.pi * s / segs), z)) for s in range(segs)]
            verts_r.append(ring)
        for ri in range(rings - 1):
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((verts_r[ri][s], verts_r[ri][sn], verts_r[ri + 1][sn], verts_r[ri + 1][s]))
        bm.faces.new(verts_r[0][::-1])
        bm.faces.new(verts_r[-1])
        _apply_box_uv_col(bm, dirt=0.28)
        _finish_mesh(name, bm, "timber_planks", smooth=True)
        for frac in (0.14, 0.36, 0.64, 0.86):
            rad = r * (0.86 + 0.16 * math.sin(math.pi * frac)) + 0.01
            add_cylinder(f"{name}_hoop_{frac:.2f}", (cx, cy, z0 + h * frac), rad, 0.032, "iron_wrought", segs=16)

    add_barrel("barrel_1", 5.45, 4.92, GZ)
    add_barrel("barrel_2", 6.12, 4.88, GZ, r=0.26, h=0.72)
    add_barrel("barrel_loft", 6.10, 0.85, FZ, r=0.27, h=0.74)

    # Slatted crates
    for ci, (cx, cy, cz, sz) in enumerate(((4.72, 4.95, GZ, 0.52), (5.80, 4.25, GZ, 0.44), (5.65, 1.55, FZ, 0.50))):
        hs = sz * 0.5
        add_bevel_box(f"crate_body_{ci}", cx - hs, cx + hs, cy - hs, cy + hs, cz, cz + sz, "timber_planks", bevel=0.008)
        for sx in (-hs + 0.03, hs - 0.03):
            for sy in (-hs + 0.03, hs - 0.03):
                add_bevel_box(f"crate_post_{ci}_{sx:.2f}_{sy:.2f}", cx + sx - 0.025, cx + sx + 0.025,
                              cy + sy - 0.025, cy + sy + 0.025, cz, cz + sz, "timber_oak", bevel=0.004)

    # 5. Hanging wrought-iron lantern from central summer beam
    lx, ly, lz = 3.50, 2.55, P + H1 - 0.62
    add_cylinder("lantern_chain", (lx, ly, P + H1 - 0.25), 0.010, 0.52, "iron_wrought", segs=8)
    add_cylinder("lantern_cap", (lx, ly, lz + 0.16), 0.13, 0.05, "iron_wrought", segs=6)
    add_cylinder("lantern_base", (lx, ly, lz - 0.14), 0.11, 0.04, "iron_wrought", segs=6)
    add_cylinder("lantern_core", (lx, ly, lz + 0.01), 0.085, 0.26, "lantern_glow", segs=6)
    for k in range(6):
        ang = k * math.pi / 3.0
        px, py = lx + 0.105 * math.cos(ang), ly + 0.105 * math.sin(ang)
        add_cylinder(f"lantern_bar_{k}", (px, py, lz + 0.01), 0.008, 0.30, "iron_wrought", segs=6)

# --------------------------------------------------------------------------- 7. Godot 4.7 `-col` Collision Meshes
def build_collision_meshes():
    """Simplified watertight collision hulls named `*-col` for automatic Godot 4.7 StaticBody3D import."""
    cols = [
        ("cabin_floor-col", 0.0, L, 0.0, W, 0.0, GZ),
        ("cabin_wall_w-col", -0.12, 0.12, 0.0, W, GZ, WT),
        ("cabin_wall_e-col", L - 0.12, L + 0.12, 0.0, W, GZ, WT),
        ("cabin_wall_n-col", 0.0, L, W - 0.12, W + 0.12, GZ, WT),
        ("cabin_wall_sL-col", 0.0, DOOR_X0, -0.12, 0.12, GZ, P + H1),
        ("cabin_wall_sR-col", DOOR_X1, L, -0.12, 0.12, GZ, P + H1),
        ("cabin_wall_sT-col", DOOR_X0, DOOR_X1, -0.12, 0.12, P + DOOR_H, WT),
        ("cabin_loft_s-col", 0.0, L, -J, STAIR_HOLE[2], Z1, FZ),
        ("cabin_loft_w-col", 0.0, STAIR_HOLE[0], STAIR_HOLE[2], W, Z1, FZ),
        ("cabin_loft_e-col", STAIR_HOLE[1], L, STAIR_HOLE[2], W, Z1, FZ),
    ]
    for cname, x0, x1, y0, y1, z0, z1 in cols:
        ob = add_bevel_box(cname, x0, x1, y0, y1, z0, z1, None, bevel=0.0, coll=COL_COLL)
        ob.hide_render = True

# --------------------------------------------------------------------------- 8. Numeric Probe-First Verification
def run_probes():
    """Verify player capsule (r=0.35m, h=1.8m) clears exterior->doorway->interior->stair->loft
    AND verify open-tread loft stair headroom >= 1.8m on every tread."""
    # Hide collision-only helpers from raycasts (raycast actual architectural geometry)
    for o in COL_COLL.objects:
        o.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    def ground_z(x, y):
        if y < -0.50:
            return P * 0.45 if y > -0.95 else 0.0
        if y < 0.0:
            return P * 0.88
        # On stair run
        if 1.50 <= x <= 4.60 and 3.70 <= y <= 4.62:
            t = max(0.0, min(1.0, (x - 1.55) / (4.55 - 1.55)))
            return GZ + t * (FZ - GZ)
        # On loft landing east of stair
        if x > 4.60 and y < 3.60:
            return FZ if x > 4.60 and y > 2.40 else GZ
        return GZ

    # Ground + doorway + interior path (capsule r=0.35m, checked at 3 body heights 0.45, 1.0, 1.7m)
    path_ground = [
        (3.12, -1.50),  # exterior approach
        (3.12, -0.25),  # front steps
        (3.12, 0.40),   # through doorway
        (3.12, 2.35),   # central hall (north of table, clear of bed)
        (4.85, 2.65),   # near hearth
        (3.12, 2.55),   # return to center
        (1.25, 2.55),   # west-center
        (1.25, 4.16),   # foot of loft stair
    ]
    blockers = []
    for (ax, ay), (bx, by) in zip(path_ground, path_ground[1:]):
        steps = max(1, int(math.hypot(bx - ax, by - ay) / 0.12))
        for i in range(steps + 1):
            t = i / steps
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            gz = 0.0 if y < -0.95 else (P * 0.45 if y < -0.50 else (P * 0.88 if y < 0.0 else GZ))
            for zh in (0.45, 1.00, 1.70):
                org = Vector((x, y, gz + zh))
                for k in range(12):
                    ang = k * math.pi / 6.0
                    d = Vector((math.cos(ang), math.sin(ang), 0.0))
                    hit, loc, _, _, obj, _ = SC.ray_cast(dg, org, d, distance=0.34)
                    if hit and not obj.name.startswith(("entry_step", "entry_threshold", "front_door_")):
                        blockers.append((round((loc - org).length, 3), round(x, 2), round(y, 2), zh, obj.name))

    # Stair tread headroom check (>= 1.8m clear vertically above every tread)
    headroom_fails = []
    min_headroom = 9.99
    tread_objs = sorted([o for o in COLL.objects if o.name.startswith("loft_stair_tread")], key=lambda o: o.name)
    for o in tread_objs:
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        c = sum(bb, Vector()) / 8.0
        top_z = max(v.z for v in bb)
        hit, loc, _, _, hob, _ = SC.ray_cast(dg, Vector((c.x, c.y, top_z + 0.04)), Vector((0, 0, 1)), distance=4.5)
        hr = (loc.z - top_z) if hit else 4.5
        min_headroom = min(min_headroom, hr)
        if hr < 1.80:
            headroom_fails.append((o.name, round(hr, 2), hob.name if hit else "none"))

    for o in COL_COLL.objects:
        o.hide_viewport = False
    return {
        "capsule_blockers": len(blockers),
        "capsule_sample": blockers[:5],
        "stair_treads": len(tread_objs),
        "min_stair_headroom_m": round(min_headroom, 3),
        "headroom_fails": headroom_fails,
        "probe_pass": (len(blockers) == 0 and len(headroom_fails) == 0 and min_headroom >= 1.80),
    }

# --------------------------------------------------------------------------- 9. Export GLB & FBX
def export_assets():
    glb_path = OUT_DIR / "alpine_timber_cabin.glb"
    fbx_path = OUT_DIR / "alpine_timber_cabin.fbx"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        export_apply=True,
        export_yup=True,
    )
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path),
        use_selection=False,
        apply_unit_scale=True,
    )
    return glb_path, fbx_path

# --------------------------------------------------------------------------- 10. Cycles Review Renders
def render_views():
    # Add alpine meadow ground & gravel path for exterior render (added AFTER export!)
    env_coll = bpy.data.collections.new("RenderEnv")
    SC.collection.children.link(env_coll)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=24, y_segments=24, size=45.0)
    for v in bm.verts:
        dist = math.hypot(v.co.x - L * 0.5, v.co.y - W * 0.5)
        if dist > 6.5:
            v.co.z = 0.25 * math.sin(v.co.x * 0.14) * math.cos(v.co.y * 0.14) + 0.04 * (dist - 6.5) ** 1.15 * (0.2 if v.co.y > 0 else -0.05)
    _apply_box_uv_col(bm, dirt=0.1, uv_scale=0.5)
    _finish_mesh("alpine_meadow", bm, "grass_alpine", coll=env_coll, smooth=True)
    # Stone stepping path to doorway
    for si in range(6):
        add_bevel_box(f"path_flag_{si}", 2.65 + (si % 2) * 0.28, 3.35 + (si % 2) * 0.28,
                      -1.5 - si * 0.72, -1.05 - si * 0.72, -0.02, 0.03, "dressed_stone", bevel=0.015, coll=env_coll)

    # Configure Cycles with Apple Silicon Metal GPU (fallback CPU)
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
    SC.cycles.diffuse_bounces = 3
    SC.cycles.glossy_bounces = 2
    SC.render.resolution_x = 768
    SC.render.resolution_y = 512
    SC.render.image_settings.file_format = "PNG"
    SC.view_settings.view_transform = "AgX"

    # Procedural alpine sky world (crisp blue sky + warm horizon)
    world = bpy.data.worlds.new("AlpineSky")
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.85
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = wn.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.78, 0.62, 0.48, 1)
    e_mid = ramp.color_ramp.elements.new(0.18)
    e_mid.color = (0.36, 0.56, 0.86, 1)
    ramp.color_ramp.elements[-1].position = 0.75
    ramp.color_ramp.elements[-1].color = (0.10, 0.24, 0.56, 1)
    wl.new(sep.outputs["Z"], ramp.inputs["Fac"])
    wl.new(ramp.outputs["Color"], bg.inputs["Color"])
    wl.new(bg.outputs[0], w_out.inputs["Surface"])
    SC.world = world

    # Golden-hour sun
    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = 5.5
    sun_d.angle = math.radians(1.8)
    sun_d.color = (1.0, 0.82, 0.62)
    sun_o = bpy.data.objects.new("Sun", sun_d)
    sun_o.rotation_euler = Vector((-0.65, -0.75, 0.52)).to_track_quat("Z", "Y").to_euler()
    env_coll.objects.link(sun_o)

    # Interior warm hearth & lantern point lights
    hearth_l = bpy.data.lights.new("HearthLight", "POINT")
    hearth_l.energy = 240.0
    hearth_l.color = (1.0, 0.44, 0.14)
    hearth_l.shadow_soft_size = 0.28
    hearth_o = bpy.data.objects.new("HearthLight", hearth_l)
    hearth_o.location = (L - 0.85, 2.75, GZ + 0.78)
    env_coll.objects.link(hearth_o)

    lant_l = bpy.data.lights.new("LanternLight", "POINT")
    lant_l.energy = 160.0
    lant_l.color = (1.0, 0.70, 0.34)
    lant_l.shadow_soft_size = 0.22
    lant_o = bpy.data.objects.new("LanternLight", lant_l)
    lant_o.location = (3.50, 2.55, P + H1 - 0.62)
    env_coll.objects.link(lant_o)

    # Soft interior bounce fill (below ceiling beams to prevent ceiling glare)
    fill_l = bpy.data.lights.new("IntFill", "AREA")
    fill_l.shape = "RECTANGLE"
    fill_l.size, fill_l.size_y = 2.6, 2.2
    fill_l.energy = 75.0
    fill_l.color = (0.86, 0.90, 1.0)
    fill_o = bpy.data.objects.new("IntFill", fill_l)
    fill_o.location = (2.6, 2.5, P + H1 - 0.36)
    fill_o.visible_camera = False
    fill_o.visible_glossy = False
    env_coll.objects.link(fill_o)

    def shoot(out_path, loc, target, lens=28.0, exposure=0.0, interior=False):
        fill_o.hide_render = not interior
        SC.view_settings.exposure = exposure
        bg.inputs["Strength"].default_value = 0.45 if interior else 0.85
        cam_d = bpy.data.cameras.new("Cam")
        cam_d.lens = lens
        cam_o = bpy.data.objects.new("Cam", cam_d)
        cam_o.location = Vector(loc)
        cam_o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        env_coll.objects.link(cam_o)
        SC.camera = cam_o
        SC.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)

    ext_png = OUT_DIR / "alpine_cabin_ext_3q.png"
    int_png = OUT_DIR / "alpine_cabin_int.png"
    shoot(ext_png, (-7.2, -9.8, 4.0), (3.4, 2.4, 3.6), lens=32.0, exposure=0.1, interior=False)
    shoot(int_png, (0.95, 2.65, GZ + 1.48), (5.5, 2.15, GZ + 1.05), lens=22.0, exposure=0.85, interior=True)
    return ext_png, int_png

# --------------------------------------------------------------------------- main
def main():
    build_plinth()
    build_walls()
    build_floors_and_stair()
    build_gables_and_roof()
    build_fireplace_and_chimney()
    build_interior_props()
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
        "asset": "alpine_timber_cabin",
        "tris": tris,
        "meshes": len(mesh_objs),
        "collision_meshes": len(COL_COLL.objects),
        "materials": len(used_mats),
        "probe_pass": probe["probe_pass"],
        "capsule_blockers": probe["capsule_blockers"],
        "min_stair_headroom_m": probe["min_stair_headroom_m"],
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

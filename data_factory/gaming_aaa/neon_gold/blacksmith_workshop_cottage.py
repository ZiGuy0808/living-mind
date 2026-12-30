"""AAA Standalone Procedural Blender 5.1 Script: Blacksmith Workshop & Living Cottage (8.5m x 5.8m).

Integrated medieval village smithy built purely with deterministic bmesh joinery and layered
procedural PBR shaders:
  - West Forge Wing (4.5m x 5.8m): coursed bevelled fieldstone walls, dressed corner quoins,
    wide double forge entrance with iron-strapped barn doors, shuttered service window with
    protruding oak counter, irregular flagstone floor, open king-post timber roof trusses.
  - East Living Cottage Wing (4.0m x 5.3m): fieldstone plinth, half-timbered oak walls (posts,
    girts, Mann braces, protruding oak pegs, warm lime plaster), leaded-glass shuttered windows,
    connecting internal doorway, staggered oak floorboards.
  - Forge Interior: raised stone forge hearth with iron-bound tapering hood & massive chimney,
    glowing coal/ember bed, mounted leather-and-oak bellows, sculpted horn anvil on iron-banded
    oak stump, water quench trough with glossy water, weapon/tool rack (hammers, tongs, blades,
    axe, horseshoes), heavy timber workbench with vice & iron ingots.
  - Living Alcove: rustic oak box bed with bedding, dining table & stools, hanging iron lanterns,
    wall shelving with ceramic pottery, iron-banded barrels & slatted crates.
  - Godot 4.7 `-col` collision meshes, numeric capsule walkability probe (r=0.35m, h=1.8m),
    .glb + .fbx exports, and crisp 768x512 Cycles exterior 3/4 + interior PNG renders.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python blacksmith_workshop_cottage.py [-- --probe]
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
COLL = bpy.data.collections.new("BlacksmithWorkshopCottage")
SC.collection.children.link(COLL)
COL_COLL = bpy.data.collections.new("Collision")
SC.collection.children.link(COL_COLL)

RNG = random.Random(7331)

# --------------------------------------------------------------------------- dimensions (metres, +Z up)
L = 8.5          # total X length: Forge [0.0..4.5] + Cottage [4.5..8.5]
W = 5.8          # total Y depth
FORGE_X = 4.5    # dividing stone/timber partition wall X
COTT_Y0 = 0.25   # cottage front setback
COTT_Y1 = 5.55   # cottage back setback
P = 0.45         # cottage plinth height (forge floor sits at low step GZ_F = 0.14, cottage at GZ_C = 0.48? Wait: level floor GZ = 0.22 makes seamless walkability!)
GZ = 0.22        # unified interior floor level (forge flagstones & cottage planks meet cleanly at internal doorway)
PLINTH_H = 0.58  # cottage masonry plinth height above ground
WALL_H = 3.05    # eaves wall plate height above GZ (WT = GZ + WALL_H = 3.27m)
WT = GZ + WALL_H
PITCH = 38.0
TAN = math.tan(math.radians(PITCH))
RY = W * 0.5     # ridge at Y = 2.90m
RISE = (W * 0.5) * TAN
SW = 0.40        # stone forge wall thickness

FORGE_DOOR = (1.15, 2.75)     # 1.60m wide double forge entrance on y=0
SERV_WIN = (3.10, 4.15)       # shuttered service window on y=0
INT_DOOR = (2.05, 3.15)       # 1.10m wide internal doorway at x=FORGE_X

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
    mul_m = nt.nodes.new("ShaderNodeMath")
    mul_m.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Red"], mul_m.inputs[0])
    nt.links.new(sep.outputs["Blue"], mul_m.inputs[1])
    mix_d = nt.nodes.new("ShaderNodeMix")
    mix_d.data_type = "RGBA"
    mix_d.blend_type = "MULTIPLY"
    mix_d.inputs["Factor"].default_value = strength
    nt.links.new(base_socket, mix_d.inputs[6])
    nt.links.new(mul_m.outputs[0], mix_d.inputs[7])
    nt.links.new(mix_d.outputs[2], bsdf.inputs["Base Color"])

def build_materials():
    # 1. Coursed fieldstone (distorted horizontal masonry courses with mortar crevices)
    m, nt, b, _ = _new_mat("fieldstone")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp_s = nt.nodes.new("ShaderNodeMapping")
    mp_s.inputs["Scale"].default_value = (1.5, 1.5, 2.8)
    nt.links.new(tc.outputs["Object"], mp_s.inputs["Vector"])
    dist_n = nt.nodes.new("ShaderNodeTexNoise")
    dist_n.inputs["Scale"].default_value = 3.0
    dist_n.inputs["Detail"].default_value = 4.0
    nt.links.new(mp_s.outputs["Vector"], dist_n.inputs["Vector"])
    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "VECTOR"
    mix_v.inputs["Factor"].default_value = 0.14
    nt.links.new(mp_s.outputs["Vector"], mix_v.inputs[4])
    nt.links.new(dist_n.outputs["Color"], mix_v.inputs[5])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 2.4
    nt.links.new(mix_v.outputs[1], vor.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 5.5
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.10, 0.095, 0.09, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.28, 0.26, 0.23, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    mortar = nt.nodes.new("ShaderNodeMapRange")
    mortar.inputs["From Min"].default_value = 0.015
    mortar.inputs["From Max"].default_value = 0.065
    nt.links.new(vor.outputs["Distance"], mortar.inputs["Value"])
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.inputs[6].default_value = (0.065, 0.06, 0.055, 1)
    nt.links.new(mortar.outputs["Result"], mx.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mx.inputs[7])
    _link_col_dirt(nt, mx.outputs[2], b, strength=0.65)
    b.inputs["Roughness"].default_value = 0.88
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.48
    bmp.inputs["Distance"].default_value = 0.03
    nt.links.new(mortar.outputs["Result"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 2. Dressed ashlar stone (quoins, lintels, flagstones, hearth)
    m, nt, b, _ = _new_mat("dressed_stone")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 8.5
    nz.inputs["Detail"].default_value = 9.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.14, 0.135, 0.125, 1)
    ramp.color_ramp.elements[1].color = (0.31, 0.29, 0.25, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.72)
    b.inputs["Roughness"].default_value = 0.80
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.28
    bmp.inputs["Distance"].default_value = 0.02
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 3. Structural aged dark oak (organic anisotropic noise grain)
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
    ramp.color_ramp.elements[0].color = (0.055, 0.035, 0.018, 1)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.145, 0.092, 0.048, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.45)
    b.inputs["Roughness"].default_value = 0.76
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.18
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 4. Warm sawn planks (organic stretched grain)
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
    ramp.color_ramp.elements[0].color = (0.14, 0.085, 0.042, 1)
    ramp.color_ramp.elements[1].position = 0.82
    ramp.color_ramp.elements[1].color = (0.27, 0.17, 0.085, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.42)
    b.inputs["Roughness"].default_value = 0.66
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.15
    bmp.inputs["Distance"].default_value = 0.008
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 5. Warm ochre lime plaster (cottage half-timber infill)
    m, nt, b, _ = _new_mat("plaster_ochre")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 5.0
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.50, 0.41, 0.29, 1)
    ramp.color_ramp.elements[1].color = (0.70, 0.60, 0.45, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.48)
    b.inputs["Roughness"].default_value = 0.88
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.22
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 6. Weathered slate / dark clay roof tiles
    m, nt, b, _ = _new_mat("roof_slate")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 7.5
    nz.inputs["Detail"].default_value = 7.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.07, 0.075, 0.085, 1)
    ramp.color_ramp.elements[1].color = (0.16, 0.165, 0.175, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    _link_col_dirt(nt, ramp.outputs["Color"], b, strength=0.35)
    b.inputs["Roughness"].default_value = 0.72
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.28
    bmp.inputs["Distance"].default_value = 0.012
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 7. Forged black iron (anvil body, tongs, hinges, hood bands)
    m, nt, b, _ = _new_mat("iron_forged")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 26.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    b.inputs["Base Color"].default_value = (0.055, 0.055, 0.062, 1)
    b.inputs["Metallic"].default_value = 0.90
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.28
    mr.inputs["To Max"].default_value = 0.56
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.18
    bmp.inputs["Distance"].default_value = 0.005
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 8. Polished forged steel (sword blades, hammer faces, anvil top face)
    m, nt, b, _ = _new_mat("steel_polished")
    b.inputs["Base Color"].default_value = (0.58, 0.60, 0.64, 1)
    b.inputs["Metallic"].default_value = 0.96
    b.inputs["Roughness"].default_value = 0.22

    # 9. Leaded glass (shadow transparent)
    m, nt, b, out = _new_mat("glass_leaded")
    b.inputs["Base Color"].default_value = (0.76, 0.84, 0.75, 1)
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

    # 10. Glowing forge coals & hot iron (mottled dark coal crust + bright orange-red heat core)
    m, nt, b, _ = _new_mat("forge_ember")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 16.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    eramp = nt.nodes.new("ShaderNodeValToRGB")
    eramp.color_ramp.elements[0].position = 0.34
    eramp.color_ramp.elements[0].color = (0.04, 0.01, 0.005, 1)
    emid = eramp.color_ramp.elements.new(0.56)
    emid.color = (0.98, 0.18, 0.01, 1)
    eramp.color_ramp.elements[-1].position = 0.80
    eramp.color_ramp.elements[-1].color = (1.0, 0.58, 0.08, 1)
    nt.links.new(nz.outputs["Fac"], eramp.inputs["Fac"])
    b.inputs["Base Color"].default_value = (0.03, 0.015, 0.01, 1)
    b.inputs["Roughness"].default_value = 0.90
    nt.links.new(eramp.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 8.5

    # 11. Quench trough dark reflective water
    m, nt, b, _ = _new_mat("quench_water")
    b.inputs["Base Color"].default_value = (0.02, 0.04, 0.045, 1)
    b.inputs["Roughness"].default_value = 0.04
    b.inputs["Coat Weight"].default_value = 0.8

    # 12. Tanned bellows leather
    m, nt, b, _ = _new_mat("leather_dark")
    b.inputs["Base Color"].default_value = (0.14, 0.075, 0.038, 1)
    b.inputs["Roughness"].default_value = 0.65

    # 13. Glazed ceramic pottery
    m, nt, b, _ = _new_mat("ceramic_glaze")
    b.inputs["Base Color"].default_value = (0.42, 0.21, 0.12, 1)
    b.inputs["Roughness"].default_value = 0.28

    # 14. Living alcove wool blanket & linen
    m, nt, b, _ = _new_mat("fabric_wool")
    b.inputs["Base Color"].default_value = (0.12, 0.22, 0.34, 1)
    b.inputs["Roughness"].default_value = 0.90
    m, nt, b, _ = _new_mat("fabric_linen")
    b.inputs["Base Color"].default_value = (0.64, 0.57, 0.44, 1)
    b.inputs["Roughness"].default_value = 0.88

    # 15. Warm lantern glow
    m, nt, b, _ = _new_mat("lantern_glow")
    b.inputs["Base Color"].default_value = (1.0, 0.78, 0.35, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.65, 0.22, 1)
    b.inputs["Emission Strength"].default_value = 12.0

    # 16. Village yard dirt & grass (render env only)
    m, nt, b, _ = _new_mat("yard_earth")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.55
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.11, 0.09, 0.065, 1)
    ramp.color_ramp.elements[1].color = (0.16, 0.18, 0.075, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.94

build_materials()

# --------------------------------------------------------------------------- bmesh helpers
def _finish_mesh(name, bm, mat_name, coll=COLL, smooth=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if "Col" in me.color_attributes:
        me.color_attributes.active_color_name = "Col"
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    if mat_name:
        ob.data.materials.append(MATS[mat_name])
    coll.objects.link(ob)
    return ob

def _apply_uv_col(bm, dirt=0.25, soot=0.0, uv_scale=1.0):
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
            zd = dirt * max(0.0, 1.0 - max(0.0, co.z) / 1.4)
            l[col] = (1.0 - zd, 1.0, 1.0 - soot, 1.0)

def add_box(name, x0, x1, y0, y1, z0, z1, mat_name, bevel=0.012, dirt=0.25, soot=0.0, coll=COLL, jitter=0.0):
    bm = bmesh.new()
    sx, sy, sz = max(0.004, x1 - x0), max(0.004, y1 - y0), max(0.004, z1 - z0)
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5), verts=bm.verts)
    if bevel > 0.0 and min(sx, sy, sz) > bevel * 2.5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    if jitter > 0.0:
        for v in bm.verts:
            v.co.x += RNG.uniform(-jitter, jitter)
            v.co.y += RNG.uniform(-jitter, jitter)
            v.co.z += RNG.uniform(-jitter, jitter)
    _apply_uv_col(bm, dirt=dirt, soot=soot)
    return _finish_mesh(name, bm, mat_name, coll=coll)

def add_beam(name, p0, p1, w, h, mat_name="timber_oak", up=(0, 0, 1), bevel=0.008, dirt=0.22):
    a, b = Vector(p0), Vector(p1)
    d = b - a
    ln = d.length
    if ln < 1e-4:
        return None
    fwd = d / ln
    upv = Vector(up)
    if abs(fwd.dot(upv)) > 0.98:
        upv = Vector((1, 0, 0)) if abs(fwd.x) < 0.9 else Vector((0, 1, 0))
    right = upv.cross(fwd).normalized()
    tup = fwd.cross(right).normalized()
    xf = Matrix.Translation((a + b) * 0.5) @ Matrix((fwd, right, tup)).transposed().to_4x4()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(ln, w, h), verts=bm.verts)
    if bevel > 0.0 and min(w, h) > bevel * 3.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    _apply_uv_col(bm, dirt=dirt)
    return _finish_mesh(name, bm, mat_name)

def add_cyl(name, center, r1, r2, depth, mat_name, segs=14, axis="Z", smooth=True, dirt=0.2):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    rot_m = Matrix.Identity(4)
    if axis == "X":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "Y")
    elif axis == "Y":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "X")
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)) @ rot_m, verts=bm.verts)
    _apply_uv_col(bm, dirt=dirt)
    return _finish_mesh(name, bm, mat_name, smooth=smooth)

def add_peg(name, pos, normal, r=0.016, ln=0.045):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=r, radius2=r * 0.85, depth=ln)
    q = Vector((0, 0, 1)).rotation_difference(Vector(normal).normalized())
    xf = Matrix.Translation(Vector(pos) + Vector(normal).normalized() * (ln * 0.25)) @ q.to_matrix().to_4x4()
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    _apply_uv_col(bm, dirt=0.3)
    return _finish_mesh(name, bm, "timber_oak")

# --------------------------------------------------------------------------- 1. Forge Fieldstone Wing
def build_forge_shell():
    # Solid coursed stone walls with openings on front (y=0), west (x=0), north (y=W)
    # Front stone wall (y=0..SW): Door [1.15..2.75, z=GZ..GZ+2.25], Service Window [3.10..4.15, z=GZ+0.92..GZ+1.82]
    add_box("fw_s_pier0", 0.0, FORGE_DOOR[0], 0.0, SW, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.18)
    add_box("fw_s_pier1", FORGE_DOOR[1], SERV_WIN[0], 0.0, SW, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.18)
    add_box("fw_s_pier2", SERV_WIN[1], FORGE_X + 0.12, 0.0, SW, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.18)
    # Over door lintel & timber beam
    add_box("fw_door_lintel", FORGE_DOOR[0] - 0.18, FORGE_DOOR[1] + 0.18, -0.02, SW + 0.02, GZ + 2.25, GZ + 2.48, "timber_oak", bevel=0.012)
    add_box("fw_door_over", FORGE_DOOR[0], FORGE_DOOR[1], 0.0, SW, GZ + 2.48, WT, "fieldstone", bevel=0.015, soot=0.22)
    add_box("fw_door_sill", FORGE_DOOR[0] - 0.10, FORGE_DOOR[1] + 0.10, -0.35, SW + 0.05, -0.05, GZ - 0.005, "dressed_stone", bevel=0.014, dirt=0.45)
    # Under & over service window + heavy oak counter slab
    add_box("fw_swin_under", SERV_WIN[0], SERV_WIN[1], 0.0, SW, -0.15, GZ + 0.90, "fieldstone", bevel=0.016, dirt=0.5)
    add_box("fw_swin_counter", SERV_WIN[0] - 0.12, SERV_WIN[1] + 0.12, -0.24, SW + 0.18, GZ + 0.88, GZ + 0.96, "timber_oak", bevel=0.01)
    add_box("fw_swin_lintel", SERV_WIN[0] - 0.16, SERV_WIN[1] + 0.16, -0.02, SW + 0.02, GZ + 1.82, GZ + 2.02, "dressed_stone", bevel=0.012)
    add_box("fw_swin_over", SERV_WIN[0], SERV_WIN[1], 0.0, SW, GZ + 2.02, WT, "fieldstone", bevel=0.015)

    # Shuttered service window jambs, shutters & displayed horseshoes on counter
    for jx, tag in ((SERV_WIN[0] + 0.03, "L"), (SERV_WIN[1] - 0.03, "R")):
        add_box(f"swin_jamb{tag}", jx - 0.04, jx + 0.04, 0.04, SW - 0.04, GZ + 0.96, GZ + 1.82, "timber_oak", bevel=0.006)
    sw_w = (SERV_WIN[1] - SERV_WIN[0]) * 0.48
    for sgn, hx, tag in ((-1, SERV_WIN[0] + 0.02, "L"), (1, SERV_WIN[1] - 0.02, "R")):
        piv = Vector((hx, -0.02, GZ + 0.96))
        rot_z = Matrix.Rotation(math.radians(152.0 * sgn), 4, "Z")
        xlo, xhi = (0.0, sw_w) if sgn < 0 else (-sw_w, 0.0)
        ob = add_box(f"swin_shutter_{tag}", xlo, xhi, -0.018, 0.018, 0.01, 0.84, "timber_planks", bevel=0.004)
        ob.matrix_world = Matrix.Translation(piv) @ rot_z
        for hz in (0.18, 0.66):
            oh = add_box(f"swin_strap_{tag}_{hz:.2f}", xlo, xlo + sw_w * 0.7 if sgn < 0 else xhi - sw_w * 0.7,
                         -0.028, -0.016, hz - 0.018, hz + 0.018, "iron_forged", bevel=0.002)
            oh.matrix_world = Matrix.Translation(piv) @ rot_z
    # Finished horseshoes displayed on service counter
    for hi, hx in enumerate((SERV_WIN[0] + 0.25, SERV_WIN[0] + 0.52, SERV_WIN[0] + 0.78)):
        add_cyl(f"counter_shoe_{hi}", (hx, -0.10, GZ + 0.975), 0.065, 0.065, 0.018, "iron_forged", segs=10)

    # Double heavy oak barn doors: left swung 155 deg outward, right swung 115 deg inward (exposes service window!)
    dw = (FORGE_DOOR[1] - FORGE_DOOR[0]) * 0.5 - 0.02
    dh = 2.20
    for sgn, hx, hy, ang_deg, tag in ((-1, FORGE_DOOR[0] + 0.02, -0.02, -158.0, "L"), (1, FORGE_DOOR[1] - 0.02, SW + 0.02, -112.0, "R")):
        piv = Vector((hx, hy, GZ + 0.01))
        rot_z = Matrix.Rotation(math.radians(ang_deg), 4, "Z")
        for pi in range(4):
            pw = dw / 4.0
            a0 = pi * pw if sgn < 0 else -(pi + 1) * pw
            a1 = (pi + 1) * pw - 0.006 if sgn < 0 else -pi * pw - 0.006
            ob = add_box(f"fdoor_{tag}_p{pi}", min(a0, a1), max(a0, a1), -0.025, 0.025, 0.0, dh, "timber_planks", bevel=0.004)
            ob.matrix_world = Matrix.Translation(piv) @ rot_z
        for hz in (0.35, dh - 0.35):
            a0, a1 = (0.0, dw * 0.72) if sgn < 0 else (-dw * 0.72, 0.0)
            oh = add_box(f"fdoor_{tag}_s{hz:.2f}", a0, a1, -0.036, -0.024, hz - 0.024, hz + 0.024, "iron_forged", bevel=0.002)
            oh.matrix_world = Matrix.Translation(piv) @ rot_z

    # West stone wall (x=0..SW, y=0..W) with small forge ventilation window at y=2.0..2.9
    add_box("fw_w_s", 0.0, SW, 0.0, 2.0, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.2)
    add_box("fw_w_n", 0.0, SW, 2.9, W, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.25)
    add_box("fw_w_under", 0.0, SW, 2.0, 2.9, -0.15, GZ + 1.25, "fieldstone", bevel=0.015)
    add_box("fw_w_lintel", -0.02, SW + 0.02, 1.85, 3.05, GZ + 1.95, GZ + 2.15, "dressed_stone", bevel=0.012)
    add_box("fw_w_over", 0.0, SW, 2.0, 2.9, GZ + 2.15, WT, "fieldstone", bevel=0.015)
    for gy in (2.22, 2.45, 2.68):
        add_cyl(f"fw_w_bar_{gy:.2f}", (SW * 0.5, gy, GZ + 1.60), 0.012, 0.012, 0.72, "iron_forged", segs=8)

    # North stone wall (y=W-SW..W, x=0..FORGE_X+0.15)
    add_box("fw_n", 0.0, FORGE_X + 0.15, W - SW, W, -0.15, WT, "fieldstone", bevel=0.018, dirt=0.5, soot=0.35)

    # Dressed stone corner quoins on west forge corners
    for qx, qy in ((0.0, 0.0), (0.0, W - 0.36)):
        z = 0.0
        i = 0
        while z < WT - 0.08:
            qh = RNG.uniform(0.28, 0.36)
            qw_x = 0.44 if i % 2 == 0 else 0.30
            qw_y = 0.30 if i % 2 == 0 else 0.44
            ya = qy - 0.02 if qy < 1.0 else W - qw_y
            yb = ya + qw_y + 0.02
            add_box(f"quoin_{qy:.0f}_{i}", -0.02, qw_x, ya, yb, z, min(WT, z + qh - 0.01), "dressed_stone", bevel=0.012, dirt=0.35)
            z += qh
            i += 1

    # Coursed projecting fieldstone relief blocks along west & front exterior for AAA stone silhouette
    for ci in range(5):
        z0 = 0.08 + ci * 0.56
        z1 = z0 + 0.46
        for bi in range(6):
            by = 0.48 + bi * 0.82 + (0.28 if ci % 2 else 0.0)
            if 1.85 < by < 3.05 and z0 > GZ + 1.0:
                continue
            if by + 0.55 < W - 0.42:
                add_box(f"relief_w_{ci}_{bi}", -0.055, 0.04, by, by + RNG.uniform(0.45, 0.68), z0, z1, "fieldstone", bevel=0.018, jitter=0.005)

    # Irregular flagstone forge floor with dark mortar bed
    add_box("forge_floor_bed", 0.15, FORGE_X + 0.05, 0.15, W - 0.15, -0.10, GZ - 0.03, "fieldstone", bevel=0.0, dirt=0.7)
    y = SW + 0.02
    fi = 0
    while y < W - SW - 0.05:
        fd = min(RNG.uniform(0.55, 0.85), W - SW - 0.02 - y)
        x = SW + 0.02
        while x < FORGE_X - 0.06:
            fw = min(RNG.uniform(0.50, 0.85), FORGE_X - 0.06 - x)
            add_box(f"flag_{fi}", x, x + fw - 0.016, y, y + fd - 0.016, GZ - 0.05, GZ + RNG.uniform(-0.004, 0.004),
                    "dressed_stone", bevel=0.012, dirt=0.45, soot=0.25)
            x += fw
            fi += 1
        y += fd

# --------------------------------------------------------------------------- 2. Half-Timbered Living Cottage Wing
def build_cottage_window(prefix, cx, cy, z0, z1, width, axis="X", out_dir=-1, sh_open=158.0):
    hw = width * 0.5
    h = z1 - z0
    if axis == "X":
        add_box(f"{prefix}_sill", cx - hw - 0.06, cx + hw + 0.06, cy - 0.13, cy + 0.13, z0 - 0.06, z0 + 0.01, "timber_oak", bevel=0.007)
        add_box(f"{prefix}_head", cx - hw - 0.06, cx + hw + 0.06, cy - 0.12, cy + 0.12, z1 - 0.01, z1 + 0.06, "timber_oak", bevel=0.007)
        for sgn, tag in ((-1, "L"), (1, "R")):
            add_box(f"{prefix}_j{tag}", cx + sgn * hw - 0.04, cx + sgn * hw + 0.04, cy - 0.11, cy + 0.11, z0, z1, "timber_oak", bevel=0.005)
        add_box(f"{prefix}_mv", cx - 0.022, cx + 0.022, cy - 0.04, cy + 0.04, z0 + 0.01, z1 - 0.01, "timber_oak", bevel=0.003)
        add_box(f"{prefix}_mh", cx - hw + 0.03, cx + hw - 0.03, cy - 0.04, cy + 0.04, z0 + h * 0.5 - 0.02, z0 + h * 0.5 + 0.02, "timber_oak", bevel=0.003)
        add_box(f"{prefix}_glass", cx - hw + 0.03, cx + hw - 0.03, cy - 0.006, cy + 0.006, z0 + 0.02, z1 - 0.02, "glass_leaded", bevel=0.0, dirt=0.0)
        for sgn, tag in ((-1, "L"), (1, "R")):
            piv = Vector((cx + sgn * (hw + 0.02), cy + out_dir * 0.115, z0))
            rot_z = Matrix.Rotation(math.radians(sh_open) * (-sgn * out_dir), 4, "Z")
            a0, a1 = (0.0, hw - 0.01) if sgn < 0 else (-(hw - 0.01), 0.0)
            ob = add_box(f"{prefix}_sh{tag}", a0, a1, -0.014, 0.014, 0.01, h - 0.01, "timber_planks", bevel=0.003)
            ob.matrix_world = Matrix.Translation(piv) @ rot_z
            oh = add_box(f"{prefix}_hs{tag}", a0, a0 + hw * 0.65 if sgn < 0 else a1 - hw * 0.65, 0.012, 0.022, h * 0.5 - 0.02, h * 0.5 + 0.02, "iron_forged", bevel=0.002)
            oh.matrix_world = Matrix.Translation(piv) @ rot_z
    else:
        add_box(f"{prefix}_sill", cx - 0.13, cx + 0.13, cy - hw - 0.06, cy + hw + 0.06, z0 - 0.06, z0 + 0.01, "timber_oak", bevel=0.007)
        add_box(f"{prefix}_head", cx - 0.12, cx + 0.12, cy - hw - 0.06, cy + hw + 0.06, z1 - 0.01, z1 + 0.06, "timber_oak", bevel=0.007)
        for sgn, tag in ((-1, "L"), (1, "R")):
            add_box(f"{prefix}_j{tag}", cx - 0.11, cx + 0.11, cy + sgn * hw - 0.04, cy + sgn * hw + 0.04, z0, z1, "timber_oak", bevel=0.005)
        add_box(f"{prefix}_mv", cx - 0.04, cx + 0.04, cy - 0.022, cy + 0.022, z0 + 0.01, z1 - 0.01, "timber_oak", bevel=0.003)
        add_box(f"{prefix}_mh", cx - 0.04, cx + 0.04, cy - hw + 0.03, cy + hw - 0.03, z0 + h * 0.5 - 0.02, z0 + h * 0.5 + 0.02, "timber_oak", bevel=0.003)
        add_box(f"{prefix}_glass", cx - 0.006, cx + 0.006, cy - hw + 0.03, cy + hw - 0.03, z0 + 0.02, z1 - 0.02, "glass_leaded", bevel=0.0, dirt=0.0)

def build_cottage_wing():
    # Masonry plinth beneath cottage perimeter
    add_box("cott_plinth_s", FORGE_X - 0.05, L + 0.06, COTT_Y0 - 0.14, COTT_Y0 + 0.14, -0.15, PLINTH_H, "fieldstone", bevel=0.016, dirt=0.5)
    add_box("cott_plinth_n", FORGE_X - 0.05, L + 0.06, COTT_Y1 - 0.14, COTT_Y1 + 0.14, -0.15, PLINTH_H, "fieldstone", bevel=0.016, dirt=0.5)
    add_box("cott_plinth_e", L - 0.14, L + 0.06, COTT_Y0 - 0.14, COTT_Y1 + 0.14, -0.15, PLINTH_H, "fieldstone", bevel=0.016, dirt=0.5)
    add_box("cott_plinth_cap_s", FORGE_X, L + 0.08, COTT_Y0 - 0.16, COTT_Y0 + 0.14, PLINTH_H - 0.05, PLINTH_H + 0.02, "dressed_stone", bevel=0.01)
    add_box("cott_plinth_cap_e", L - 0.14, L + 0.08, COTT_Y0 - 0.16, COTT_Y1 + 0.16, PLINTH_H - 0.05, PLINTH_H + 0.02, "dressed_stone", bevel=0.01)

    # Half-timbered front wall (y = COTT_Y0, x = FORGE_X..L), window [5.75..6.95, z=GZ+0.92..GZ+1.82]
    z0_t = PLINTH_H
    add_box("cw_s_sill", FORGE_X - 0.05, L + 0.05, COTT_Y0 - 0.11, COTT_Y0 + 0.11, z0_t, z0_t + 0.15, "timber_oak", bevel=0.008)
    add_box("cw_s_plate", FORGE_X - 0.05, L + 0.05, COTT_Y0 - 0.11, COTT_Y0 + 0.11, WT - 0.18, WT, "timber_oak", bevel=0.008)
    for i, px in enumerate((FORGE_X + 0.05, 5.72, 6.98, L)):
        add_box(f"cw_s_post{i}", px - 0.09, px + 0.09, COTT_Y0 - 0.105, COTT_Y0 + 0.105, z0_t + 0.12, WT - 0.16, "timber_oak", bevel=0.007)
        add_peg(f"cw_s_peg{i}", (px, COTT_Y0 - 0.105, WT - 0.10), (0, -1, 0))
    # Plaster infill & Mann braces
    add_box("cw_s_pl0", FORGE_X + 0.12, 5.66, COTT_Y0 - 0.08, COTT_Y0 + 0.08, z0_t + 0.12, WT - 0.16, "plaster_ochre", bevel=0.004)
    add_box("cw_s_pl1", 7.04, L - 0.08, COTT_Y0 - 0.08, COTT_Y0 + 0.08, z0_t + 0.12, WT - 0.16, "plaster_ochre", bevel=0.004)
    add_box("cw_s_plW_b", 5.72, 6.98, COTT_Y0 - 0.08, COTT_Y0 + 0.08, z0_t + 0.12, GZ + 0.92, "plaster_ochre", bevel=0.003)
    add_box("cw_s_plW_t", 5.72, 6.98, COTT_Y0 - 0.08, COTT_Y0 + 0.08, GZ + 1.82, WT - 0.16, "plaster_ochre", bevel=0.003)
    add_beam("cw_s_brace0", (FORGE_X + 0.16, COTT_Y0, z0_t + 0.85), (5.64, COTT_Y0, WT - 0.22), 0.11, 0.165, "timber_oak", up=(0, 1, 0))
    add_beam("cw_s_brace1", (L - 0.12, COTT_Y0, z0_t + 0.85), (7.06, COTT_Y0, WT - 0.22), 0.11, 0.165, "timber_oak", up=(0, 1, 0))
    build_cottage_window("cott_win_s", 6.35, COTT_Y0, GZ + 0.92, GZ + 1.82, 1.20, axis="X", out_dir=-1, sh_open=162.0)

    # Half-timbered north wall (y = COTT_Y1, x = FORGE_X..L)
    add_box("cw_n_sill", FORGE_X - 0.05, L + 0.05, COTT_Y1 - 0.11, COTT_Y1 + 0.11, z0_t, z0_t + 0.15, "timber_oak", bevel=0.008)
    add_box("cw_n_plate", FORGE_X - 0.05, L + 0.05, COTT_Y1 - 0.11, COTT_Y1 + 0.11, WT - 0.18, WT, "timber_oak", bevel=0.008)
    for i, px in enumerate((FORGE_X + 0.05, 5.85, 7.15, L)):
        add_box(f"cw_n_post{i}", px - 0.09, px + 0.09, COTT_Y1 - 0.105, COTT_Y1 + 0.105, z0_t + 0.12, WT - 0.16, "timber_oak", bevel=0.007)
    add_box("cw_n_pl", FORGE_X + 0.10, L - 0.08, COTT_Y1 - 0.08, COTT_Y1 + 0.08, z0_t + 0.12, WT - 0.16, "plaster_ochre", bevel=0.004)
    add_beam("cw_n_brace0", (5.85, COTT_Y1, z0_t + 0.95), (FORGE_X + 0.15, COTT_Y1, WT - 0.22), 0.11, 0.165, "timber_oak", up=(0, 1, 0))
    add_beam("cw_n_brace1", (7.15, COTT_Y1, z0_t + 0.95), (L - 0.12, COTT_Y1, WT - 0.22), 0.11, 0.165, "timber_oak", up=(0, 1, 0))

    # Half-timbered east gable wall (x = L, y = COTT_Y0..COTT_Y1) with leaded window at y=2.25..3.35
    add_box("cw_e_sill", L - 0.11, L + 0.11, COTT_Y0 - 0.04, COTT_Y1 + 0.04, z0_t, z0_t + 0.15, "timber_oak", bevel=0.008)
    add_box("cw_e_plate", L - 0.11, L + 0.11, COTT_Y0 - 0.06, COTT_Y1 + 0.06, WT - 0.18, WT, "timber_oak", bevel=0.008)
    for i, py in enumerate((COTT_Y0, 2.20, 3.40, COTT_Y1)):
        add_box(f"cw_e_post{i}", L - 0.105, L + 0.105, py - 0.09, py + 0.09, z0_t + 0.12, WT - 0.16, "timber_oak", bevel=0.007)
        add_peg(f"cw_e_peg{i}", (L + 0.105, py, WT - 0.10), (1, 0, 0))
    add_box("cw_e_pl0", L - 0.08, L + 0.08, COTT_Y0 + 0.08, 2.15, z0_t + 0.12, WT - 0.16, "plaster_ochre", bevel=0.004)
    add_box("cw_e_pl1", L - 0.08, L + 0.08, 3.45, COTT_Y1 - 0.08, z0_t + 0.12, WT - 0.16, "plaster_ochre", bevel=0.004)
    add_box("cw_e_plW_b", L - 0.08, L + 0.08, 2.20, 3.40, z0_t + 0.12, GZ + 0.96, "plaster_ochre", bevel=0.003)
    add_box("cw_e_plW_t", L - 0.08, L + 0.08, 2.20, 3.40, GZ + 1.86, WT - 0.16, "plaster_ochre", bevel=0.003)
    add_beam("cw_e_brace0", (L, COTT_Y0 + 0.14, z0_t + 0.85), (L, 2.12, WT - 0.22), 0.11, 0.165, "timber_oak", up=(1, 0, 0))
    add_beam("cw_e_brace1", (L, COTT_Y1 - 0.14, z0_t + 0.85), (L, 3.48, WT - 0.22), 0.11, 0.165, "timber_oak", up=(1, 0, 0))
    build_cottage_window("cott_win_e", L, 2.80, GZ + 0.96, GZ + 1.86, 1.10, axis="Y", out_dir=1)

    # Internal dividing wall between Forge & Cottage (x = FORGE_X) with open doorway [2.05..3.15]
    add_box("part_s", FORGE_X - 0.12, FORGE_X + 0.12, COTT_Y0, INT_DOOR[0], GZ - 0.05, WT, "plaster_ochre", bevel=0.008)
    add_box("part_n", FORGE_X - 0.12, FORGE_X + 0.12, INT_DOOR[1], COTT_Y1, GZ - 0.05, WT, "plaster_ochre", bevel=0.008)
    add_box("part_over", FORGE_X - 0.12, FORGE_X + 0.12, INT_DOOR[0], INT_DOOR[1], GZ + 2.08, WT, "plaster_ochre", bevel=0.006)
    for py, tag in ((INT_DOOR[0] - 0.04, "S"), (INT_DOOR[1] + 0.04, "N")):
        add_box(f"part_jamb{tag}", FORGE_X - 0.14, FORGE_X + 0.14, py - 0.05, py + 0.05, GZ, GZ + 2.15, "timber_oak", bevel=0.006)
    add_box("part_head", FORGE_X - 0.14, FORGE_X + 0.14, INT_DOOR[0] - 0.12, INT_DOOR[1] + 0.12, GZ + 2.06, GZ + 2.20, "timber_oak", bevel=0.007)
    # Swung-open internal oak door (pivoted at south jamb, swung 115 deg into cottage)
    piv = Vector((FORGE_X + 0.12, INT_DOOR[0] + 0.03, GZ + 0.01))
    rot_z = Matrix.Rotation(math.radians(-115.0), 4, "Z")
    ob = add_box("int_door_leaf", -0.02, 0.02, 0.0, 1.02, 0.0, 2.02, "timber_planks", bevel=0.005)
    ob.matrix_world = Matrix.Translation(piv) @ rot_z

    # Cottage staggered oak plank floor + skirting
    add_box("cott_subfloor", FORGE_X + 0.05, L - 0.05, COTT_Y0 + 0.05, COTT_Y1 - 0.05, -0.08, GZ - 0.025, "timber_oak", bevel=0.0)
    y = COTT_Y0 + 0.12
    bi = 0
    while y < COTT_Y1 - 0.12:
        bw = min(RNG.uniform(0.24, 0.30), COTT_Y1 - 0.12 - y)
        add_box(f"cfb_{bi}", FORGE_X + 0.10, L - 0.10, y, y + bw - 0.005, GZ - 0.025, GZ, "timber_planks", bevel=0.003, dirt=0.2)
        y += bw
        bi += 1
    # Cottage ceiling joists & attic floor planks so cottage feels warm & enclosed
    for i in range(7):
        x = FORGE_X + 0.20 + (L - FORGE_X - 0.40) * i / 6.0
        add_beam(f"cott_joist_{i}", (x, COTT_Y0, WT - 0.12), (x, COTT_Y1, WT - 0.12), 0.14, 0.18, "timber_oak")
    add_box("cott_ceiling", FORGE_X + 0.05, L - 0.05, COTT_Y0 + 0.05, COTT_Y1 - 0.05, WT - 0.02, WT + 0.03, "timber_planks", bevel=0.0)

# --------------------------------------------------------------------------- 3. Roof Trusses, Gables & Slate Shingles
def build_roof():
    ridge_z = WT + RISE
    over_x = 0.45
    over_y = 0.52

    # West stone gable & East half-timbered gable
    bm_w = bmesh.new()
    for xs in ((0.0, SW),):
        v0 = bm_w.verts.new((xs[0], 0.0, WT))
        v1 = bm_w.verts.new((xs[0], W, WT))
        v2 = bm_w.verts.new((xs[0], RY, ridge_z))
        v3 = bm_w.verts.new((xs[1], 0.0, WT))
        v4 = bm_w.verts.new((xs[1], W, WT))
        v5 = bm_w.verts.new((xs[1], RY, ridge_z))
        bm_w.faces.new((v0, v1, v2))
        bm_w.faces.new((v5, v4, v3))
        bm_w.faces.new((v0, v3, v4, v1))
        bm_w.faces.new((v1, v4, v5, v2))
        bm_w.faces.new((v2, v5, v3, v0))
    _apply_uv_col(bm_w, dirt=0.35, soot=0.25)
    _finish_mesh("gable_west_stone", bm_w, "fieldstone")

    bm_e = bmesh.new()
    v0 = bm_e.verts.new((L - 0.08, COTT_Y0, WT))
    v1 = bm_e.verts.new((L - 0.08, COTT_Y1, WT))
    v2 = bm_e.verts.new((L - 0.08, RY, ridge_z))
    v3 = bm_e.verts.new((L + 0.08, COTT_Y0, WT))
    v4 = bm_e.verts.new((L + 0.08, COTT_Y1, WT))
    v5 = bm_e.verts.new((L + 0.08, RY, ridge_z))
    bm_e.faces.new((v0, v1, v2))
    bm_e.faces.new((v5, v4, v3))
    bm_e.faces.new((v0, v3, v4, v1))
    bm_e.faces.new((v1, v4, v5, v2))
    bm_e.faces.new((v2, v5, v3, v0))
    _apply_uv_col(bm_e, dirt=0.2)
    _finish_mesh("gable_east_plaster", bm_e, "plaster_ochre")
    add_beam("gable_e_tie", (L, COTT_Y0, WT + 0.08), (L, COTT_Y1, WT + 0.08), 0.16, 0.18, "timber_oak")
    add_beam("gable_e_king", (L, RY, WT + 0.10), (L, RY, ridge_z - 0.08), 0.15, 0.16, "timber_oak")

    # Exposed king-post roof trusses across the forge + rafters
    add_beam("roof_ridge", (-over_x, RY, ridge_z - 0.06), (L + over_x, RY, ridge_z - 0.06), 0.16, 0.22, "timber_oak")
    for tx in (1.55, 3.05, FORGE_X):
        add_beam(f"truss_tie_{tx:.2f}", (tx, 0.15, WT + 0.06), (tx, W - 0.15, WT + 0.06), 0.18, 0.20, "timber_oak")
        add_beam(f"truss_king_{tx:.2f}", (tx, RY, WT + 0.10), (tx, RY, ridge_z - 0.06), 0.15, 0.15, "timber_oak")
        for sgn in (-1, 1):
            add_beam(f"truss_strut_{tx:.2f}_{sgn}", (tx, RY, WT + 0.35), (tx, RY + sgn * 1.25, WT + RISE * 0.56), 0.11, 0.13, "timber_oak")
    n_raf = 13
    for i in range(n_raf):
        rx = -over_x + 0.08 + (L + 2 * over_x - 0.16) * i / (n_raf - 1)
        for sgn in (-1, 1):
            ye = (W + over_y) if sgn > 0 else (-over_y)
            ze = ridge_z - abs(ye - RY) * TAN
            add_beam(f"rafter_{i}_{sgn}", (rx, RY, ridge_z), (rx, ye, ze), 0.10, 0.14, "timber_oak")

    # Roof sheathing + overlapping dark slate tiles
    slope_len = (W * 0.5 + over_y) / math.cos(math.radians(PITCH)) + 0.12
    for sgn, tag in ((-1, "front"), (1, "back")):
        ang = math.radians(PITCH) * sgn
        dy = sgn * math.cos(math.radians(PITCH))
        dz = -math.sin(math.radians(PITCH))
        ny = sgn * math.sin(math.radians(PITCH))
        nz = math.cos(math.radians(PITCH))
        mid_s = slope_len * 0.5
        ob = add_box(f"roof_sheath_{tag}", -over_x - 0.02, L + over_x + 0.02, -slope_len * 0.5, slope_len * 0.5, -0.02, 0.02, "timber_oak", bevel=0.0)
        ob.matrix_world = Matrix.Translation((0.0, RY + dy * mid_s + ny * 0.085, ridge_z + dz * mid_s + nz * 0.085)) @ Matrix.Rotation(-ang, 4, "X")

        bm = bmesh.new()
        n_c = 14
        c_step = (slope_len - 0.12) / n_c
        for ci in range(n_c):
            sp = 0.06 + ci * c_step
            x = -over_x - 0.04 + (0.14 if ci % 2 else 0.0)
            while x < L + over_x + 0.02:
                tw = min(RNG.uniform(0.28, 0.38), L + over_x + 0.04 - x)
                if tw < 0.08:
                    break
                sy_w = RY + dy * sp
                # Skip forge chimney penetration (x=0.65..2.05, y=4.15..5.45)
                if 0.65 < x + tw * 0.5 < 2.05 and sy_w > 4.05:
                    x += tw + 0.008
                    continue
                tlen = c_step * 1.25
                tilt = math.radians(-PITCH * sgn + RNG.uniform(-1.0, 1.0) + 1.8 * sgn)
                py_w = RY + dy * (sp + tlen * 0.5) + ny * (0.118 + RNG.uniform(-0.003, 0.004))
                pz_w = ridge_z + dz * (sp + tlen * 0.5) + nz * (0.118 + RNG.uniform(-0.003, 0.004))
                res = bmesh.ops.create_cube(bm, size=1.0)
                vs = res["verts"]
                bmesh.ops.scale(bm, vec=(tw - 0.008, tlen, 0.020), verts=vs)
                bmesh.ops.rotate(bm, matrix=Matrix.Rotation(tilt, 3, "X"), verts=vs)
                bmesh.ops.translate(bm, vec=(x + tw * 0.5, py_w, pz_w), verts=vs)
                x += tw
        _apply_uv_col(bm, dirt=0.22, soot=0.15)
        _finish_mesh(f"roof_tiles_{tag}", bm, "roof_slate")

    add_box("roof_ridge_cap", -over_x - 0.05, L + over_x + 0.05, RY - 0.12, RY + 0.12, ridge_z + 0.07, ridge_z + 0.20, "roof_slate", bevel=0.02)
    for gx, tag in ((-over_x - 0.02, "W"), (L + over_x + 0.02, "E")):
        for sgn in (-1, 1):
            ye = (W + over_y + 0.05) if sgn > 0 else (-over_y - 0.05)
            ze = ridge_z - abs(ye - RY) * TAN + 0.05
            add_beam(f"barge_{tag}_{sgn}", (gx, RY, ridge_z + 0.12), (gx, ye, ze), 0.045, 0.20, "timber_oak")

# --------------------------------------------------------------------------- 4. Forge Hearth, Chimney, Anvil, Trough, Rack, Workbench
def build_forge_equipment():
    # 1. Stone forge hearth & hood (x=0.45..2.20, y=4.05..5.40)
    fx0, fx1, fy0, fy1 = 0.45, 2.20, 4.05, 5.40
    hz = GZ + 0.86
    add_box("forge_hearth_base", fx0, fx1, fy0, fy1, GZ - 0.02, hz, "fieldstone", bevel=0.022, dirt=0.35, soot=0.45)
    add_box("forge_hearth_cap", fx0 - 0.04, fx1 + 0.04, fy0 - 0.04, fy1, hz - 0.08, hz + 0.02, "dressed_stone", bevel=0.012, soot=0.55)
    # Stone fireback & cheek wall
    add_box("forge_fireback", fx0, fx1, fy1 - 0.28, fy1, hz, WT + 0.2, "dressed_stone", bevel=0.015, soot=0.90)
    add_box("forge_cheek_w", fx0, fx0 + 0.24, fy0 + 0.10, fy1, hz, GZ + 2.05, "fieldstone", bevel=0.015, soot=0.75)
    # Glowing coal/ember mound + iron grate + hot glowing iron bar
    for k in range(18):
        ex = (fx0 + fx1) * 0.5 + RNG.uniform(-0.42, 0.42)
        ey = (fy0 + fy1) * 0.5 + RNG.uniform(-0.30, 0.25)
        er = RNG.uniform(0.055, 0.105)
        add_box(f"forge_coal_{k}", ex - er, ex + er, ey - er, ey + er, hz, hz + er * 1.15, "forge_ember", bevel=0.016, dirt=0.0)
    add_beam("hot_iron_bar", (1.28, 4.65, hz + 0.08), (1.75, 4.02, hz + 0.20), 0.035, 0.025, "forge_ember")
    # Tapering iron-bound stone/plaster smoke hood + massive stone chimney stack
    bm = bmesh.new()
    lo = [(fx0 - 0.04, fy0 - 0.04), (fx1 + 0.04, fy0 - 0.04), (fx1 + 0.04, fy1), (fx0 - 0.04, fy1)]
    hi = [(0.75, 4.25), (1.95, 4.25), (1.95, 5.40), (0.75, 5.40)]
    v_lo = [bm.verts.new((x, y, GZ + 1.98)) for x, y in lo]
    v_hi = [bm.verts.new((x, y, WT + 0.35)) for x, y in hi]
    for i in range(4):
        k = (i + 1) % 4
        bm.faces.new((v_lo[i], v_lo[k], v_hi[k], v_hi[i]))
    bm.faces.new(v_hi)
    _apply_uv_col(bm, dirt=0.25, soot=0.75)
    _finish_mesh("forge_hood", bm, "iron_forged")
    # Iron hood rim band & chimney stack rising 1.3m above ridge
    add_box("forge_hood_rim", fx0 - 0.06, fx1 + 0.06, fy0 - 0.06, fy0 + 0.04, GZ + 1.94, GZ + 2.04, "iron_forged", bevel=0.005)
    top_z = WT + RISE + 1.25
    add_box("forge_chimney", 0.72, 1.98, 4.22, 5.42, WT + 0.25, top_z, "fieldstone", bevel=0.025, dirt=0.25, soot=0.55)
    add_box("forge_chimney_cap", 0.62, 2.08, 4.12, 5.52, top_z - 0.20, top_z + 0.05, "dressed_stone", bevel=0.015, soot=0.5)
    # Iron rain hood over chimney
    for cx in (0.78, 1.92):
        for cy in (4.28, 5.36):
            add_cyl(f"chim_post_{cx:.2f}_{cy:.2f}", (cx, cy, top_z + 0.22), 0.022, 0.022, 0.38, "iron_forged", segs=8)
    add_box("chim_raincap", 0.66, 2.04, 4.16, 5.48, top_z + 0.38, top_z + 0.44, "iron_forged", bevel=0.008)

    # Double leather & oak forge bellows beside the hearth
    bx, by, bz = 2.52, 4.68, hz + 0.12
    add_box("bellows_frame", bx - 0.06, bx + 0.06, by - 0.22, by + 0.22, GZ, bz + 0.28, "timber_oak", bevel=0.006)
    add_box("bellows_bot", bx - 0.28, bx + 0.38, by - 0.28, by + 0.28, bz - 0.14, bz - 0.08, "timber_planks", bevel=0.01)
    add_box("bellows_bag", bx - 0.24, bx + 0.34, by - 0.24, by + 0.24, bz - 0.08, bz + 0.16, "leather_dark", bevel=0.03)
    add_box("bellows_top", bx - 0.28, bx + 0.38, by - 0.28, by + 0.28, bz + 0.16, bz + 0.22, "timber_planks", bevel=0.01)
    add_cyl("bellows_nozzle", (bx - 0.42, by, bz + 0.02), 0.04, 0.065, 0.42, "iron_forged", segs=10, axis="X")
    add_beam("bellows_lever", (bx + 0.35, by, bz + 0.24), (bx + 0.55, by - 0.55, bz + 0.65), 0.04, 0.04, "timber_oak")

    # 2. Horn Anvil on Iron-Banded Oak Stump (x=1.95, y=2.68)
    ax, ay = 1.95, 2.68
    stump_h = 0.62
    add_cyl("anvil_stump", (ax, ay, GZ + stump_h * 0.5), 0.30, 0.27, stump_h, "timber_oak", segs=16, dirt=0.35)
    for hz_b in (GZ + 0.14, GZ + stump_h - 0.12):
        add_cyl(f"stump_band_{hz_b:.2f}", (ax, ay, hz_b), 0.295, 0.295, 0.04, "iron_forged", segs=16)
    az = GZ + stump_h
    # London-pattern horn anvil: flared base, narrow waist, wide working face, polished top, tapered horn
    add_box("anvil_base", ax - 0.22, ax + 0.22, ay - 0.14, ay + 0.14, az, az + 0.08, "iron_forged", bevel=0.012)
    add_box("anvil_waist", ax - 0.15, ax + 0.15, ay - 0.085, ay + 0.085, az + 0.08, az + 0.22, "iron_forged", bevel=0.015)
    add_box("anvil_body", ax - 0.28, ax + 0.22, ay - 0.10, ay + 0.10, az + 0.22, az + 0.33, "iron_forged", bevel=0.01)
    add_box("anvil_face", ax - 0.29, ax + 0.22, ay - 0.102, ay + 0.102, az + 0.32, az + 0.355, "steel_polished", bevel=0.005)
    add_cyl("anvil_horn", (ax + 0.38, ay, az + 0.285), 0.085, 0.018, 0.34, "steel_polished", segs=14, axis="X")
    # Resting forging hammer on anvil face
    add_beam("anvil_hammer_h", (ax - 0.15, ay - 0.16, az + 0.38), (ax + 0.06, ay + 0.16, az + 0.38), 0.028, 0.024, "timber_planks")
    add_box("anvil_hammer_hd", ax - 0.02, ax + 0.12, ay + 0.09, ay + 0.17, az + 0.355, az + 0.425, "iron_forged", bevel=0.006)

    # 3. Water Quench Trough beside anvil (x=3.15, y=3.45)
    qx0, qx1, qy0, qy1 = 2.82, 3.62, 3.18, 3.72
    qh = 0.68
    add_box("trough_bot", qx0, qx1, qy0, qy1, GZ, GZ + 0.10, "timber_oak", bevel=0.008)
    add_box("trough_s", qx0, qx1, qy0, qy0 + 0.06, GZ + 0.08, GZ + qh, "timber_planks", bevel=0.006)
    add_box("trough_n", qx0, qx1, qy1 - 0.06, qy1, GZ + 0.08, GZ + qh, "timber_planks", bevel=0.006)
    add_box("trough_w", qx0, qx0 + 0.06, qy0, qy1, GZ + 0.08, GZ + qh, "timber_planks", bevel=0.006)
    add_box("trough_e", qx1 - 0.06, qx1, qy0, qy1, GZ + 0.08, GZ + qh, "timber_planks", bevel=0.006)
    for zb in (GZ + 0.22, GZ + qh - 0.10):
        add_box(f"trough_band_s_{zb:.2f}", qx0 - 0.015, qx1 + 0.015, qy0 - 0.012, qy0 + 0.01, zb - 0.02, zb + 0.02, "iron_forged", bevel=0.002)
        add_box(f"trough_band_n_{zb:.2f}", qx0 - 0.015, qx1 + 0.015, qy1 - 0.01, qy1 + 0.012, zb - 0.02, zb + 0.02, "iron_forged", bevel=0.002)
    add_box("trough_water", qx0 + 0.055, qx1 - 0.055, qy0 + 0.055, qy1 - 0.055, GZ + qh - 0.12, GZ + qh - 0.08, "quench_water", bevel=0.0)

    # 4. Weapon & Tool Rack along West Forge Wall (x=0.45..0.72, y=0.75..2.95)
    rx = 0.56
    for py in (0.85, 2.85):
        add_box(f"rack_post_{py:.2f}", rx - 0.05, rx + 0.05, py - 0.05, py + 0.05, GZ, GZ + 1.85, "timber_oak", bevel=0.006)
    for rz in (GZ + 0.45, GZ + 1.15, GZ + 1.65):
        add_box(f"rack_rail_{rz:.2f}", rx - 0.04, rx + 0.06, 0.80, 2.90, rz - 0.035, rz + 0.035, "timber_oak", bevel=0.004)
    # 3 forged sword blades leaning/mounted on rack
    for si, sy in enumerate((1.08, 1.32, 1.56)):
        add_box(f"rack_blade_{si}", rx + 0.04, rx + 0.065, sy - 0.022, sy + 0.022, GZ + 0.55, GZ + 1.48 + si * 0.05, "steel_polished", bevel=0.004)
        add_box(f"rack_guard_{si}", rx + 0.03, rx + 0.08, sy - 0.095, sy + 0.095, GZ + 0.50, GZ + 0.55, "iron_forged", bevel=0.004)
        add_cyl(f"rack_grip_{si}", (rx + 0.055, sy, GZ + 0.40), 0.018, 0.016, 0.20, "leather_dark", segs=8)
    # 2 long forge tongs
    for ti, ty in enumerate((1.92, 2.12)):
        add_cyl(f"rack_tongL_{ti}", (rx + 0.05, ty - 0.015, GZ + 1.15), 0.009, 0.009, 0.78, "iron_forged", segs=8)
        add_cyl(f"rack_tongR_{ti}", (rx + 0.05, ty + 0.015, GZ + 1.15), 0.009, 0.009, 0.78, "iron_forged", segs=8)
    # 3 forge hammers hanging on top rail
    for hi, hy in enumerate((2.38, 2.56, 2.74)):
        add_cyl(f"rack_ham_h_{hi}", (rx + 0.06, hy, GZ + 1.44), 0.016, 0.014, 0.42, "timber_planks", segs=8)
        add_box(f"rack_ham_hd_{hi}", rx + 0.02, rx + 0.10, hy - 0.055, hy + 0.055, GZ + 1.62, GZ + 1.69, "iron_forged", bevel=0.005)

    # 5. Heavy Timber Workbench along North Forge Wall (x=2.95..4.28, y=4.58..5.35)
    wx0, wx1, wy0, wy1 = 2.95, 4.28, 4.58, 5.35
    wh = 0.86
    add_box("bench_top", wx0, wx1, wy0, wy1, GZ + wh - 0.08, GZ + wh, "timber_planks", bevel=0.008)
    add_box("bench_shelf", wx0 + 0.08, wx1 - 0.08, wy0 + 0.08, wy1 - 0.08, GZ + 0.24, GZ + 0.29, "timber_planks", bevel=0.004)
    for lx in (wx0 + 0.08, wx1 - 0.08):
        for ly in (wy0 + 0.08, wy1 - 0.08):
            add_box(f"wb_leg_{lx:.2f}_{ly:.2f}", lx - 0.05, lx + 0.05, ly - 0.05, ly + 0.05, GZ, GZ + wh - 0.07, "timber_oak", bevel=0.006)
    # Iron post vice + iron ingots + chisel on workbench
    add_box("wb_vice_jaw", wx0 + 0.18, wx0 + 0.34, wy0 - 0.12, wy0 + 0.06, GZ + wh - 0.02, GZ + wh + 0.14, "iron_forged", bevel=0.006)
    add_cyl("wb_vice_post", (wx0 + 0.26, wy0 - 0.06, GZ + wh * 0.5), 0.025, 0.025, wh, "iron_forged", segs=10)
    for ii in range(4):
        add_box(f"iron_ingot_{ii}", wx1 - 0.52 + (ii % 2) * 0.18, wx1 - 0.38 + (ii % 2) * 0.18,
                wy0 + 0.16, wy0 + 0.44, GZ + wh + (ii // 2) * 0.055, GZ + wh + 0.05 + (ii // 2) * 0.055, "iron_forged", bevel=0.006)

    # Hanging forge iron lantern
    lx, ly, lz = 2.65, 2.35, WT - 0.65
    add_cyl("forge_lant_ch", (lx, ly, WT - 0.25), 0.010, 0.010, 0.55, "iron_forged", segs=8)
    add_cyl("forge_lant_cap", (lx, ly, lz + 0.16), 0.13, 0.05, 0.08, "iron_forged", segs=6)
    add_cyl("forge_lant_core", (lx, ly, lz), 0.085, 0.085, 0.24, "lantern_glow", segs=6)
    add_cyl("forge_lant_bot", (lx, ly, lz - 0.14), 0.10, 0.10, 0.04, "iron_forged", segs=6)

# --------------------------------------------------------------------------- 5. Living Alcove Dressing
def build_living_alcove():
    # Box bed in north-east corner (x=6.30..8.18, y=4.15..5.25)
    bx0, bx1, by0, by1 = 6.30, 8.18, 4.15, 5.25
    for px in (bx0 + 0.05, bx1 - 0.05):
        for py in (by0 + 0.05, by1 - 0.05):
            add_box(f"cbed_p_{px:.2f}_{py:.2f}", px - 0.05, px + 0.05, py - 0.05, py + 0.05, GZ, GZ + (0.95 if px > 7.5 else 0.70), "timber_oak", bevel=0.006)
    add_box("cbed_head", bx1 - 0.09, bx1 - 0.02, by0 + 0.04, by1 - 0.04, GZ + 0.22, GZ + 0.88, "timber_planks", bevel=0.005)
    add_box("cbed_foot", bx0 + 0.02, bx0 + 0.09, by0 + 0.04, by1 - 0.04, GZ + 0.22, GZ + 0.65, "timber_planks", bevel=0.005)
    add_box("cbed_side_s", bx0 + 0.06, bx1 - 0.06, by0 + 0.02, by0 + 0.08, GZ + 0.20, GZ + 0.42, "timber_oak", bevel=0.005)
    add_box("cbed_matt", bx0 + 0.10, bx1 - 0.10, by0 + 0.08, by1 - 0.08, GZ + 0.34, GZ + 0.54, "fabric_linen", bevel=0.04)
    add_box("cbed_pillow", bx1 - 0.52, bx1 - 0.14, by0 + 0.16, by1 - 0.16, GZ + 0.52, GZ + 0.67, "fabric_linen", bevel=0.05)
    add_box("cbed_blanket", bx0 + 0.06, bx1 - 0.56, by0 + 0.06, by1 - 0.06, GZ + 0.48, GZ + 0.59, "fabric_wool", bevel=0.035)

    # Oak dining table & two stools (x=6.45..7.95, y=0.90..1.72)
    tx0, tx1, ty0, ty1 = 6.45, 7.95, 0.90, 1.72
    th = 0.76
    add_box("ctab_top", tx0, tx1, ty0, ty1, GZ + th - 0.045, GZ + th, "timber_planks", bevel=0.006)
    for lx in (tx0 + 0.16, tx1 - 0.16):
        for ly in (ty0 + 0.12, ty1 - 0.12):
            add_box(f"ctab_leg_{lx:.2f}_{ly:.2f}", lx - 0.04, lx + 0.04, ly - 0.04, ly + 0.04, GZ, GZ + th - 0.04, "timber_oak", bevel=0.005)
    for si, (sx, sy) in enumerate(((6.85, 2.02), (7.55, 2.02))):
        add_cyl(f"stool_top_{si}", (sx, sy, GZ + 0.44), 0.18, 0.18, 0.04, "timber_planks", segs=12)
        for k in range(3):
            ang = k * 2 * math.pi / 3.0
            add_beam(f"stool_leg_{si}_{k}", (sx + 0.10 * math.cos(ang), sy + 0.10 * math.sin(ang), GZ + 0.42),
                     (sx + 0.15 * math.cos(ang), sy + 0.15 * math.sin(ang), GZ), 0.032, 0.032, "timber_oak")
    # Table pottery & lantern
    add_cyl("ctab_jug", (tx0 + 0.42, (ty0 + ty1) * 0.5, GZ + th + 0.12), 0.075, 0.055, 0.24, "ceramic_glaze", segs=14)
    add_cyl("ctab_bowl", (tx1 - 0.45, (ty0 + ty1) * 0.5, GZ + th + 0.035), 0.10, 0.08, 0.07, "ceramic_glaze", segs=14)

    # Barrels & crate in cottage north-west corner (x=4.85..5.85, y=4.65..5.25)
    def add_barrel(name, cx, cy, z0, r=0.27, h=0.74):
        bm = bmesh.new()
        rings, segs = 7, 14
        vr = []
        for ri in range(rings):
            t = ri / (rings - 1)
            rad = r * (0.86 + 0.16 * math.sin(math.pi * t))
            vr.append([bm.verts.new((cx + rad * math.cos(2 * math.pi * s / segs), cy + rad * math.sin(2 * math.pi * s / segs), z0 + t * h)) for s in range(segs)])
        for ri in range(rings - 1):
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((vr[ri][s], vr[ri][sn], vr[ri + 1][sn], vr[ri + 1][s]))
        bm.faces.new(vr[0][::-1])
        bm.faces.new(vr[-1])
        _apply_uv_col(bm, dirt=0.25)
        _finish_mesh(name, bm, "timber_planks", smooth=True)
        for f in (0.16, 0.42, 0.72, 0.88):
            rad = r * (0.86 + 0.16 * math.sin(math.pi * f)) + 0.01
            add_cyl(f"{name}_h{f:.2f}", (cx, cy, z0 + h * f), rad, rad, 0.03, "iron_forged", segs=16)

    add_barrel("cott_barrel_1", 5.02, 5.02, GZ)
    add_barrel("cott_barrel_2", 5.62, 5.02, GZ, r=0.25, h=0.68)
    add_box("cott_crate", 4.78, 5.26, 0.55, 1.05, GZ, GZ + 0.48, "timber_planks", bevel=0.008)

    # Cottage hanging lantern
    lx, ly, lz = 6.45, 2.85, WT - 0.65
    add_cyl("cott_lant_ch", (lx, ly, WT - 0.25), 0.010, 0.010, 0.55, "iron_forged", segs=8)
    add_cyl("cott_lant_cap", (lx, ly, lz + 0.15), 0.12, 0.05, 0.07, "iron_forged", segs=6)
    add_cyl("cott_lant_core", (lx, ly, lz), 0.08, 0.08, 0.22, "lantern_glow", segs=6)

# --------------------------------------------------------------------------- 6. Godot 4.7 `-col` Collision Meshes
def build_collision_meshes():
    cols = [
        ("smithy_floor-col", 0.0, L, 0.0, W, -0.05, GZ),
        ("smithy_w_wall-col", 0.0, SW, 0.0, W, GZ, WT),
        ("smithy_n_wall-col", 0.0, L, W - SW, W, GZ, WT),
        ("smithy_e_wall-col", L - 0.15, L + 0.12, COTT_Y0, COTT_Y1, GZ, WT),
        ("smithy_s_w-col", 0.0, FORGE_DOOR[0], 0.0, SW, GZ, WT),
        ("smithy_s_m-col", FORGE_DOOR[1], FORGE_X, 0.0, SW, GZ, WT),
        ("smithy_s_e-col", FORGE_X, L, COTT_Y0 - 0.12, COTT_Y0 + 0.12, GZ, WT),
        ("smithy_part_s-col", FORGE_X - 0.12, FORGE_X + 0.12, COTT_Y0, INT_DOOR[0], GZ, WT),
        ("smithy_part_n-col", FORGE_X - 0.12, FORGE_X + 0.12, INT_DOOR[1], COTT_Y1, GZ, WT),
    ]
    for cname, x0, x1, y0, y1, z0, z1 in cols:
        ob = add_box(cname, x0, x1, y0, y1, z0, z1, None, bevel=0.0, coll=COL_COLL)
        ob.hide_render = True

# --------------------------------------------------------------------------- 7. Numeric Capsule Walkability Probe
def run_probes():
    for o in COL_COLL.objects:
        o.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    path = [
        (1.95, -1.60),  # yard approach
        (1.95, 0.10),   # wide forge entrance
        (1.95, 1.40),   # forge floor south of anvil
        (3.20, 1.65),   # east of anvil, south of quench trough
        (3.85, 2.60),   # approach internal doorway
        (4.50, 2.60),   # through internal doorway
        (5.65, 2.60),   # living alcove center
        (5.75, 1.55),   # beside table
    ]
    blockers = []
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        steps = max(1, int(math.hypot(bx - ax, by - ay) / 0.12))
        for i in range(steps + 1):
            t = i / steps
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            gz = 0.0 if y < -0.35 else GZ
            for zh in (0.45, 1.00, 1.70):
                org = Vector((x, y, gz + zh))
                for k in range(12):
                    ang = k * math.pi / 6.0
                    d = Vector((math.cos(ang), math.sin(ang), 0.0))
                    hit, loc, _, _, obj, _ = SC.ray_cast(dg, org, d, distance=0.34)
                    if hit and not obj.name.startswith(("fw_door_sill", "fdoor_", "int_door_")):
                        blockers.append((round((loc - org).length, 3), round(x, 2), round(y, 2), zh, obj.name))

    for o in COL_COLL.objects:
        o.hide_viewport = False
    return {
        "capsule_blockers": len(blockers),
        "capsule_sample": blockers[:5],
        "probe_pass": len(blockers) == 0,
    }

# --------------------------------------------------------------------------- 8. Exports & Cycles Renders
def export_assets():
    glb_path = OUT_DIR / "blacksmith_workshop_cottage.glb"
    fbx_path = OUT_DIR / "blacksmith_workshop_cottage.fbx"
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", export_apply=True, export_yup=True)
    bpy.ops.export_scene.fbx(filepath=str(fbx_path), use_selection=False, apply_unit_scale=True)
    return glb_path, fbx_path

def render_views():
    env_coll = bpy.data.collections.new("RenderEnv")
    SC.collection.children.link(env_coll)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=20, y_segments=20, size=45.0)
    _apply_uv_col(bm, dirt=0.2, uv_scale=0.5)
    _finish_mesh("yard_ground", bm, "yard_earth", coll=env_coll, smooth=True)
    # Irregular stepping flagstones outside forge entrance (natural village yard transition)
    for fi, (fx0, fx1, fy0, fy1) in enumerate((
        (1.05, 1.88, -1.05, -0.32), (1.94, 2.82, -1.12, -0.34),
        (1.30, 2.25, -1.85, -1.16), (2.32, 3.15, -1.78, -1.18),
        (1.55, 2.48, -2.55, -1.92),
    )):
        add_box(f"yard_flag_{fi}", fx0, fx1, fy0, fy1, -0.02, 0.025, "dressed_stone", bevel=0.014, dirt=0.65, coll=env_coll)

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

    world = bpy.data.worlds.new("VillageSky")
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.78
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = wn.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.82, 0.58, 0.40, 1)
    em = ramp.color_ramp.elements.new(0.20)
    em.color = (0.34, 0.50, 0.78, 1)
    ramp.color_ramp.elements[-1].position = 0.78
    ramp.color_ramp.elements[-1].color = (0.10, 0.22, 0.50, 1)
    wl.new(sep.outputs["Z"], ramp.inputs["Fac"])
    wl.new(ramp.outputs["Color"], bg.inputs["Color"])
    wl.new(bg.outputs[0], w_out.inputs["Surface"])
    SC.world = world

    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = 5.2
    sun_d.angle = math.radians(2.0)
    sun_d.color = (1.0, 0.78, 0.55)
    sun_o = bpy.data.objects.new("Sun", sun_d)
    sun_o.rotation_euler = Vector((-0.60, -0.78, 0.46)).to_track_quat("Z", "Y").to_euler()
    env_coll.objects.link(sun_o)

    # Strong warm forge hearth firelight + lantern lights
    fl = bpy.data.lights.new("ForgeFire", "POINT")
    fl.energy = 420.0
    fl.color = (1.0, 0.36, 0.08)
    fl.shadow_soft_size = 0.32
    fo = bpy.data.objects.new("ForgeFire", fl)
    fo.location = (1.42, 4.45, GZ + 1.32)
    env_coll.objects.link(fo)

    for name, loc, eng in (("ForgeLant", (2.65, 2.35, WT - 0.65), 140.0), ("CottLant", (6.45, 2.85, WT - 0.65), 180.0)):
        ld = bpy.data.lights.new(name, "POINT")
        ld.energy = eng
        ld.color = (1.0, 0.68, 0.32)
        ld.shadow_soft_size = 0.22
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        env_coll.objects.link(lo)

    fill_d = bpy.data.lights.new("IntFill", "AREA")
    fill_d.shape = "RECTANGLE"
    fill_d.size, fill_d.size_y = 2.6, 2.8
    fill_d.energy = 110.0
    fill_d.color = (0.80, 0.88, 1.0)
    fill_o = bpy.data.objects.new("IntFill", fill_d)
    fill_o.location = (2.4, 2.4, WT - 0.20)
    fill_o.visible_camera = False
    fill_o.visible_glossy = False
    env_coll.objects.link(fill_o)

    def shoot(out_path, loc, target, lens=28.0, exposure=0.0, interior=False):
        fill_o.hide_render = not interior
        SC.view_settings.exposure = exposure
        bg.inputs["Strength"].default_value = 0.45 if interior else 0.78
        cd = bpy.data.cameras.new("Cam")
        cd.lens = lens
        co = bpy.data.objects.new("Cam", cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        env_coll.objects.link(co)
        SC.camera = co
        SC.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)

    ext_png = OUT_DIR / "blacksmith_ext_3q.png"
    int_png = OUT_DIR / "blacksmith_int.png"
    shoot(ext_png, (-5.5, -8.2, 3.4), (4.2, 2.5, 2.4), lens=32.0, exposure=0.1, interior=False)
    shoot(int_png, (3.65, 1.45, GZ + 1.50), (1.35, 3.75, GZ + 1.02), lens=21.0, exposure=0.85, interior=True)
    return ext_png, int_png

def main():
    build_forge_shell()
    build_cottage_wing()
    build_roof()
    build_forge_equipment()
    build_living_alcove()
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
        "asset": "blacksmith_workshop_cottage",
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

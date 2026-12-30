"""AAA Standalone Procedural Blender 5.1 Script: Sci-Fi Orbital Command Deck (10m x 8m).

Enterable hard-surface starship bridge built purely with deterministic bmesh chamfered sci-fi
joinery and layered procedural PBR + emissive shaders:
  - 6 chamfered arched titanium hull ribs & recessed structural conduit bays
  - Angled panoramic bow viewport bay with heavy canted titanium mullions & starfield view
  - Perforated dark gunmetal steel floor grating over illuminated under-floor conduit bay
  - Elevated command dais (2 chamfered steel steps + guardrails) with sculpted Captain's Chair
  - Illuminated cyan holographic tactical projection table with floating orbital planet, rings,
    and tactical vector arcs
  - Dual curved helm & tactical consoles with glowing cyan/amber instrument displays & operator seats
  - Rear chamfered blast-door bulkhead doorway (1.8m clear width) with numeric capsule walkability
    probe (r=0.35m, h=1.8m) & Godot 4.7 `-col` collision meshes
  - Exports outputs/scifi_command_deck.glb + .fbx and renders outputs/scifi_deck_int.png.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python scifi_orbital_command_deck.py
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
COLL = bpy.data.collections.new("SciFiCommandDeck")
SC.collection.children.link(COLL)
COL_COLL = bpy.data.collections.new("Collision")
SC.collection.children.link(COL_COLL)

RNG = random.Random(2187)

# --------------------------------------------------------------------------- dimensions (metres, +Z up)
L = 10.0         # X width (port x=0 -> starboard x=10.0)
W = 8.0          # Y depth (bow viewport y=0 -> aft bulkhead y=8.0)
H = 4.0          # deck ceiling height
GZ = 0.0         # main deck grating height
DAIS_Z = 0.30    # elevated command dais height
DOOR_X = (4.10, 5.90)  # 1.80m clear bulkhead doorway at y = W

# --------------------------------------------------------------------------- procedural PBR materials (11 materials)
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
    # 1. Brushed titanium hull ribs & bulkhead armor
    _, nt, b, _ = _new_mat("titanium_hull")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 7.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.14, 0.16, 0.19, 1)
    ramp.color_ramp.elements[1].color = (0.24, 0.27, 0.31, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.86
    b.inputs["Roughness"].default_value = 0.34
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.10
    bmp.inputs["Distance"].default_value = 0.005
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 2. Dark carbon-composite interior wall panels
    _, nt, b, _ = _new_mat("carbon_panel")
    b.inputs["Base Color"].default_value = (0.045, 0.052, 0.064, 1)
    b.inputs["Metallic"].default_value = 0.55
    b.inputs["Roughness"].default_value = 0.42

    # 3. Perforated dark gunmetal steel floor grating
    _, nt, b, _ = _new_mat("gunmetal_grating")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.inputs["Scale"].default_value = 18.0
    br.inputs["Mortar Size"].default_value = 0.18
    br.inputs["Color1"].default_value = (0.11, 0.125, 0.145, 1)
    br.inputs["Color2"].default_value = (0.09, 0.105, 0.125, 1)
    br.inputs["Mortar"].default_value = (0.015, 0.018, 0.022, 1)
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.90
    b.inputs["Roughness"].default_value = 0.36
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.35
    bmp.inputs["Distance"].default_value = 0.01
    nt.links.new(br.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs[0], b.inputs["Normal"])

    # 4. Chrome hydraulic & power conduits
    _, nt, b, _ = _new_mat("chrome_conduit")
    b.inputs["Base Color"].default_value = (0.68, 0.72, 0.76, 1)
    b.inputs["Metallic"].default_value = 0.98
    b.inputs["Roughness"].default_value = 0.16

    # 5. Tactical dark leather (captain's chair & helm seats)
    _, nt, b, _ = _new_mat("leather_tactical")
    b.inputs["Base Color"].default_value = (0.06, 0.065, 0.075, 1)
    b.inputs["Roughness"].default_value = 0.46

    # 6. Amber safety hazard trim
    _, nt, b, _ = _new_mat("hazard_amber")
    b.inputs["Base Color"].default_value = (0.85, 0.48, 0.05, 1)
    b.inputs["Roughness"].default_value = 0.42

    # 7. Armored starship viewport glass (shadow-transparent)
    _, nt, b, out = _new_mat("glass_viewport")
    b.inputs["Base Color"].default_value = (0.68, 0.86, 0.96, 1)
    b.inputs["Roughness"].default_value = 0.04
    b.inputs["Transmission Weight"].default_value = 0.92
    b.inputs["IOR"].default_value = 1.48
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.90, 0.95, 1.0, 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs["Fac"])
    nt.links.new(b.outputs[0], mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])

    # 8. Holographic cyan projection material (Fresnel + scanline emission + transparency!)
    _, nt, b, out = _new_mat("holo_cyan")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.08, 0.88, 1.0, 1)
    em.inputs["Strength"].default_value = 6.5
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38
    add_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Fresnel"], add_s.inputs["Fac"])
    nt.links.new(tr.outputs[0], add_s.inputs[1])
    nt.links.new(em.outputs[0], add_s.inputs[2])
    nt.links.new(add_s.outputs[0], out.inputs["Surface"])

    # 9. Emissive cyan console display screen (procedural UI grid)
    _, nt, b, _ = _new_mat("screen_cyan")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wv = nt.nodes.new("ShaderNodeTexWave")
    wv.inputs["Scale"].default_value = 24.0
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.01, 0.16, 0.24, 1)
    ramp.color_ramp.elements[1].color = (0.10, 0.85, 1.0, 1)
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    b.inputs["Base Color"].default_value = (0.02, 0.08, 0.12, 1)
    nt.links.new(ramp.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 4.5
    b.inputs["Roughness"].default_value = 0.12

    # 10. Emissive amber tactical status screen
    _, nt, b, _ = _new_mat("screen_amber")
    b.inputs["Base Color"].default_value = (0.10, 0.04, 0.01, 1)
    b.inputs["Emission Color"].default_value = (1.0, 0.52, 0.08, 1)
    b.inputs["Emission Strength"].default_value = 5.0
    b.inputs["Roughness"].default_value = 0.14

    # 11. Cool white-blue architectural hull LED strip
    _, nt, b, _ = _new_mat("led_strip_cool")
    b.inputs["Base Color"].default_value = (0.85, 0.94, 1.0, 1)
    b.inputs["Emission Color"].default_value = (0.76, 0.92, 1.0, 1)
    b.inputs["Emission Strength"].default_value = 8.5

build_materials()

# --------------------------------------------------------------------------- bmesh hard-surface primitives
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

def add_box(name, x0, x1, y0, y1, z0, z1, mat_name, bevel=0.015, coll=COLL):
    bm = bmesh.new()
    sx, sy, sz = max(0.004, x1 - x0), max(0.004, y1 - y0), max(0.004, z1 - z0)
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5), verts=bm.verts)
    if bevel > 0.0 and min(sx, sy, sz) > bevel * 2.5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    return _finish(name, bm, mat_name, coll=coll)

def add_beam(name, p0, p1, w, h, mat_name="titanium_hull", up=(0, 0, 1), bevel=0.012):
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
    if bevel > 0.0 and min(w, h) > bevel * 2.5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    return _finish(name, bm, mat_name)

def add_cyl(name, center, r1, r2, depth, mat_name, segs=20, axis="Z", smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    rot_m = Matrix.Identity(4)
    if axis == "X":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "Y")
    elif axis == "Y":
        rot_m = Matrix.Rotation(math.pi / 2.0, 4, "X")
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)) @ rot_m, verts=bm.verts)
    return _finish(name, bm, mat_name, smooth=smooth)

# --------------------------------------------------------------------------- 1. Hull Ribs, Viewport Bay & Deck Grating
def build_hull_and_deck():
    # Sub-floor illuminated conduit bay + segmented perforated steel grating panels
    add_box("subfloor_hull", -0.2, L + 0.2, -0.2, W + 0.2, -0.35, -0.18, "carbon_panel", bevel=0.0)
    for ci, cx in enumerate((2.2, 5.0, 7.8)):
        add_cyl(f"sub_pipe_{ci}", (cx, W * 0.5, -0.11), 0.055, 0.055, W - 0.6, "chrome_conduit", segs=12, axis="Y")
    # Grating tiles across deck with subtle gap seams
    for ix in range(5):
        for iy in range(4):
            x0, x1 = 0.08 + ix * 1.96, 0.08 + (ix + 1) * 1.96 - 0.03
            y0, y1 = 0.08 + iy * 1.96, 0.08 + (iy + 1) * 1.96 - 0.03
            add_box(f"deck_grate_{ix}_{iy}", x0, x1, y0, y1, -0.05, GZ, "gunmetal_grating", bevel=0.008)

    # Side carbon hull walls + ceiling armor
    add_box("hull_wall_port", -0.25, 0.05, 0.0, W, -0.15, H, "carbon_panel", bevel=0.01)
    add_box("hull_wall_stbd", L - 0.05, L + 0.25, 0.0, W, -0.15, H, "carbon_panel", bevel=0.01)
    add_box("hull_ceiling", -0.25, L + 0.25, -0.20, W + 0.20, H - 0.05, H + 0.25, "carbon_panel", bevel=0.01)

    # 6 Chamfered Arched Titanium Hull Ribs spanning Port -> Ceiling -> Starboard!
    rib_ys = [0.25, 1.75, 3.25, 4.75, 6.25, 7.75]
    for ri, ry in enumerate(rib_ys):
        # Angled polygonal sci-fi arch profile in X-Z plane
        pts = [
            (0.06, 0.0), (0.06, 2.35), (1.15, 3.65), (3.20, H - 0.14),
            (6.80, H - 0.14), (8.85, 3.65), (L - 0.06, 2.35), (L - 0.06, 0.0),
        ]
        for si in range(len(pts) - 1):
            a = (pts[si][0], ry, pts[si][1])
            b = (pts[si + 1][0], ry, pts[si + 1][1])
            add_beam(f"hull_rib_{ri}_{si}", a, b, 0.34, 0.28, "titanium_hull", up=(0, 1, 0), bevel=0.025)
        # Integrated cool LED rib accent strips on angled upper haunches
        add_beam(f"rib_led_p_{ri}", (0.32, ry, 2.55), (1.28, ry, 3.52), 0.04, 0.05, "led_strip_cool", up=(0, 1, 0), bevel=0.0)
        add_beam(f"rib_led_s_{ri}", (L - 0.32, ry, 2.55), (L - 1.28, ry, 3.52), 0.04, 0.05, "led_strip_cool", up=(0, 1, 0), bevel=0.0)

    # Longitudinal ceiling spine & glowing overhead light troughs
    for cx in (3.25, 6.75):
        add_box(f"ceil_spine_{cx:.1f}", cx - 0.14, cx + 0.14, 0.2, W - 0.2, H - 0.22, H - 0.04, "titanium_hull", bevel=0.015)
        add_box(f"ceil_led_{cx:.1f}", cx - 0.04, cx + 0.04, 0.6, W - 0.6, H - 0.24, H - 0.20, "led_strip_cool", bevel=0.0)

    # Angled Panoramic Bow Viewport Bay (y = 0.0)
    add_box("vp_lower_bulk", 0.0, L, -0.35, 0.20, -0.15, 0.92, "titanium_hull", bevel=0.02)
    add_box("vp_upper_bulk", 0.0, L, -0.35, 0.20, 3.32, H + 0.15, "titanium_hull", bevel=0.02)
    add_box("vp_side_p", 0.0, 1.15, -0.35, 0.20, 0.90, 3.35, "titanium_hull", bevel=0.02)
    add_box("vp_side_s", L - 1.15, L, -0.35, 0.20, 0.90, 3.35, "titanium_hull", bevel=0.02)
    # Forward-raked viewport mullions & panoramic armored glass
    for mx in (1.15, 3.40, 6.60, 8.85):
        add_beam(f"vp_mull_{mx:.2f}", (mx, 0.05, 0.88), (mx, -0.32, 3.38), 0.18, 0.22, "titanium_hull", up=(1, 0, 0), bevel=0.018)
    # Angled panoramic glass pane
    bm_g = bmesh.new()
    v0 = bm_g.verts.new((1.15, 0.02, 0.92))
    v1 = bm_g.verts.new((8.85, 0.02, 0.92))
    v2 = bm_g.verts.new((8.85, -0.30, 3.34))
    v3 = bm_g.verts.new((1.15, -0.30, 3.34))
    bm_g.faces.new((v0, v1, v2, v3))
    _finish("viewport_glass", bm_g, "glass_viewport")

    # Rear Aft Bulkhead with Open Chamfered Blast Doorway (x = DOOR_X = 4.10..5.90, h = 2.40m)
    add_box("aft_wall_p", 0.0, DOOR_X[0], W - 0.24, W + 0.12, -0.15, H, "titanium_hull", bevel=0.02)
    add_box("aft_wall_s", DOOR_X[1], L, W - 0.24, W + 0.12, -0.15, H, "titanium_hull", bevel=0.02)
    add_box("aft_wall_over", DOOR_X[0] - 0.10, DOOR_X[1] + 0.10, W - 0.24, W + 0.12, 2.40, H, "titanium_hull", bevel=0.02)
    # Chamfered blast-door frame + amber hazard threshold
    for dx, tag in ((DOOR_X[0], "L"), (DOOR_X[1], "R")):
        add_box(f"bdoor_jamb_{tag}", dx - 0.12, dx + 0.12, W - 0.30, W + 0.16, 0.0, 2.46, "carbon_panel", bevel=0.015)
        add_box(f"bdoor_stripe_{tag}", dx - 0.06, dx + 0.06, W - 0.31, W - 0.28, 0.15, 2.25, "hazard_amber", bevel=0.004)
    add_box("bdoor_header", DOOR_X[0] - 0.22, DOOR_X[1] + 0.22, W - 0.32, W + 0.16, 2.38, 2.62, "titanium_hull", bevel=0.02)
    add_box("bdoor_status", 4.65, 5.35, W - 0.34, W - 0.30, 2.46, 2.54, "screen_cyan", bevel=0.002)

    # Port & Starboard wall tactical status displays + chrome power conduits
    for sx, sgn, tag in ((0.10, 1, "port"), (L - 0.10, -1, "stbd")):
        for yi, wy in enumerate((2.50, 5.50)):
            add_box(f"wall_frame_{tag}_{yi}", sx - 0.05, sx + 0.05, wy - 0.68, wy + 0.68, 1.32, 2.22, "titanium_hull", bevel=0.012)
            ox = sx + sgn * 0.045
            add_box(f"wall_scr_{tag}_{yi}", ox - 0.015, ox + 0.015, wy - 0.60, wy + 0.60, 1.40, 2.14,
                    "screen_cyan" if yi == 0 else "screen_amber", bevel=0.002)
        for cz in (0.45, 0.68):
            add_cyl(f"wall_cond_{tag}_{cz:.2f}", (sx + sgn * 0.06, W * 0.5, cz), 0.032, 0.032, W - 0.8, "chrome_conduit", segs=10, axis="Y")

# --------------------------------------------------------------------------- 2. Elevated Command Dais, Captain's Chair, Holotable & Consoles
def build_bridge_stations():
    # 1. Elevated Command Dais (x = 3.55..6.45, y = 4.35..6.45, z = 0..DAIS_Z)
    dx0, dx1, dy0, dy1 = 3.55, 6.45, 4.35, 6.45
    add_box("dais_base", dx0, dx1, dy0, dy1, GZ, DAIS_Z, "titanium_hull", bevel=0.025)
    add_box("dais_top_plate", dx0 + 0.10, dx1 - 0.10, dy0 + 0.10, dy1 - 0.10, DAIS_Z - 0.02, DAIS_Z + 0.015, "gunmetal_grating", bevel=0.008)
    add_box("dais_trim_f", dx0 + 0.05, dx1 - 0.05, dy0 - 0.01, dy0 + 0.05, DAIS_Z - 0.06, DAIS_Z - 0.01, "led_strip_cool", bevel=0.0)
    # 2 chamfered access steps on aft side of dais
    add_box("dais_step_1", 4.35, 5.65, dy1, dy1 + 0.34, GZ, DAIS_Z * 0.55, "titanium_hull", bevel=0.012)
    add_box("dais_step_trim", 4.38, 5.62, dy1 + 0.32, dy1 + 0.35, DAIS_Z * 0.50, DAIS_Z * 0.55, "hazard_amber", bevel=0.002)
    # Guard rails flanking command dais
    for rx, tag in ((dx0 + 0.08, "P"), (dx1 - 0.08, "S")):
        for py in (dy0 + 0.15, dy1 - 0.15):
            add_cyl(f"dais_post_{tag}_{py:.1f}", (rx, py, DAIS_Z + 0.44), 0.024, 0.024, 0.88, "chrome_conduit", segs=10)
        add_beam(f"dais_rail_{tag}", (rx, dy0 + 0.12, DAIS_Z + 0.86), (rx, dy1 - 0.12, DAIS_Z + 0.86), 0.036, 0.036, "chrome_conduit")

    # Sculpted Captain's Command Chair on center of dais (x=5.0, y=5.35, facing -Y viewport!)
    cx, cy, cz = 5.0, 5.35, DAIS_Z
    add_cyl("capt_ped_base", (cx, cy, cz + 0.06), 0.38, 0.32, 0.12, "titanium_hull", segs=12)
    add_cyl("capt_ped_stem", (cx, cy, cz + 0.24), 0.14, 0.12, 0.26, "carbon_panel", segs=12)
    add_box("capt_seat", cx - 0.34, cx + 0.34, cy - 0.32, cy + 0.28, cz + 0.36, cz + 0.48, "leather_tactical", bevel=0.035)
    add_box("capt_back_shell", cx - 0.36, cx + 0.36, cy + 0.24, cy + 0.36, cz + 0.42, cz + 1.32, "titanium_hull", bevel=0.03)
    add_box("capt_back_pad", cx - 0.30, cx + 0.30, cy + 0.18, cy + 0.27, cz + 0.48, cz + 1.18, "leather_tactical", bevel=0.03)
    add_box("capt_headrest", cx - 0.20, cx + 0.20, cy + 0.16, cy + 0.26, cz + 1.18, cz + 1.36, "leather_tactical", bevel=0.03)
    for sgn, tag in ((-1, "L"), (1, "R")):
        ax = cx + sgn * 0.38
        add_box(f"capt_arm_{tag}", ax - 0.08, ax + 0.08, cy - 0.32, cy + 0.24, cz + 0.46, cz + 0.68, "titanium_hull", bevel=0.015)
        add_box(f"capt_arm_scr_{tag}", ax - 0.055, ax + 0.055, cy - 0.26, cy - 0.02, cz + 0.675, cz + 0.695, "screen_cyan", bevel=0.002)

    # 2. Illuminated Cyan Holographic Tactical Projection Table (x = 5.0, y = 2.65)
    hx, hy = 5.0, 2.65
    add_cyl("holo_base", (hx, hy, GZ + 0.10), 0.78, 0.64, 0.20, "titanium_hull", segs=8, smooth=False)
    add_cyl("holo_col", (hx, hy, GZ + 0.46), 0.42, 0.48, 0.54, "carbon_panel", segs=8, smooth=False)
    add_cyl("holo_rim", (hx, hy, GZ + 0.80), 0.88, 0.94, 0.16, "titanium_hull", segs=8, smooth=False)
    add_cyl("holo_lens", (hx, hy, GZ + 0.885), 0.66, 0.66, 0.02, "screen_cyan", segs=24)
    # Floating Holographic Tactical Projection (orbital planet + tilted tactical rings + wireframe ship markers!)
    hz = GZ + 1.48
    bm_p = bmesh.new()
    bmesh.ops.create_icosphere(bm_p, subdivisions=3, radius=0.30)
    bmesh.ops.translate(bm_p, vec=(hx, hy, hz), verts=bm_p.verts)
    _finish("holo_planet", bm_p, "holo_cyan", smooth=True)
    # Dual angled holographic orbital rings
    for ri, (rad, rx_d, ry_d) in enumerate(((0.56, 22.0, 12.0), (0.72, -16.0, 28.0))):
        bm_r = bmesh.new()
        segs = 32
        r_tube = 0.014
        ring_v = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            c_pt = Vector((rad * math.cos(a), rad * math.sin(a), 0.0))
            n_out = Vector((math.cos(a), math.sin(a), 0.0))
            ring_v.append([bm_r.verts.new(c_pt + n_out * (r_tube * math.cos(k * math.pi / 2)) + Vector((0, 0, r_tube * math.sin(k * math.pi / 2)))) for k in range(4)])
        for s in range(segs):
            sn = (s + 1) % segs
            for k in range(4):
                kn = (k + 1) % 4
                bm_r.faces.new((ring_v[s][k], ring_v[sn][k], ring_v[sn][kn], ring_v[s][kn]))
        rot_m = Matrix.Rotation(math.radians(rx_d), 4, "X") @ Matrix.Rotation(math.radians(ry_d), 4, "Y")
        bmesh.ops.transform(bm_r, matrix=Matrix.Translation((hx, hy, hz)) @ rot_m, verts=bm_r.verts)
        _finish(f"holo_ring_{ri}", bm_r, "holo_cyan", smooth=True)
    # Floating tactical fleet markers around hologram
    for mi in range(5):
        ang = mi * 2.0 * math.pi / 5.0 + 0.4
        mx, my, mz = hx + 0.62 * math.cos(ang), hy + 0.62 * math.sin(ang), hz + 0.14 * math.sin(mi * 1.7)
        add_cyl(f"holo_ship_{mi}", (mx, my, mz), 0.032, 0.002, 0.09, "screen_amber", segs=4, axis="Y", smooth=False)

    # 3. Dual Curved Helm & Tactical Consoles flanking the bow viewport
    for sgn, tag in ((-1, "port"), (1, "stbd")):
        # 2 angled console wings per side forming a sleek cockpit curve
        segments = [
            (5.0 + sgn * 2.35, 1.48, sgn * 18.0),
            (5.0 + sgn * 3.55, 2.05, sgn * 42.0),
        ]
        for ci, (kx, ky, yaw_deg) in enumerate(segments):
            piv = Vector((kx, ky, GZ))
            rz = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
            # Pedestal + angled console top + tilted holographic screen
            p1 = add_box(f"cons_ped_{tag}_{ci}", -0.58, 0.58, -0.32, 0.28, 0.0, 0.78, "titanium_hull", bevel=0.015)
            p1.matrix_world = Matrix.Translation(piv) @ rz
            p2 = add_box(f"cons_desk_{tag}_{ci}", -0.64, 0.64, -0.40, 0.36, 0.76, 0.88, "carbon_panel", bevel=0.012)
            p2.matrix_world = Matrix.Translation(piv) @ rz
            p3 = add_box(f"cons_keys_{tag}_{ci}", -0.54, 0.54, -0.26, 0.26, 0.88, 0.90, "screen_cyan" if ci == 0 else "screen_amber", bevel=0.002)
            p3.matrix_world = Matrix.Translation(piv) @ rz
            # Angled upper holographic monitor glass
            p4 = add_box(f"cons_mon_f_{tag}_{ci}", -0.58, 0.58, -0.04, 0.04, 0.0, 0.48, "titanium_hull", bevel=0.008)
            p4.matrix_world = Matrix.Translation(piv) @ rz @ Matrix.Translation((0.0, -0.32, 0.86)) @ Matrix.Rotation(math.radians(-22.0), 4, "X")
            p5 = add_box(f"cons_mon_s_{tag}_{ci}", -0.52, 0.52, 0.035, 0.055, 0.04, 0.44, "screen_cyan" if ci == 0 else "screen_amber", bevel=0.002)
            p5.matrix_world = Matrix.Translation(piv) @ rz @ Matrix.Translation((0.0, -0.32, 0.86)) @ Matrix.Rotation(math.radians(-22.0), 4, "X")
        # Operator helm seat behind inner console
        ox, oy = 5.0 + sgn * 2.15, 2.35
        add_cyl(f"op_base_{tag}", (ox, oy, GZ + 0.05), 0.26, 0.22, 0.10, "titanium_hull", segs=12)
        add_cyl(f"op_stem_{tag}", (ox, oy, GZ + 0.24), 0.06, 0.06, 0.30, "chrome_conduit", segs=10)
        add_box(f"op_seat_{tag}", ox - 0.24, ox + 0.24, oy - 0.24, oy + 0.22, GZ + 0.38, GZ + 0.46, "leather_tactical", bevel=0.025)
        add_box(f"op_back_{tag}", ox - 0.22, ox + 0.22, oy + 0.18, oy + 0.26, GZ + 0.44, GZ + 0.98, "leather_tactical", bevel=0.025)

# --------------------------------------------------------------------------- 3. Godot 4.7 `-col` Collision Meshes
def build_collision_meshes():
    cols = [
        ("deck_floor-col", 0.0, L, 0.0, W, -0.25, GZ),
        ("deck_ceil-col", 0.0, L, 0.0, W, H - 0.05, H + 0.25),
        ("deck_wall_p-col", -0.25, 0.10, 0.0, W, GZ, H),
        ("deck_wall_s-col", L - 0.10, L + 0.25, 0.0, W, GZ, H),
        ("deck_bow-col", 0.0, L, -0.35, 0.15, GZ, H),
        ("deck_aft_p-col", 0.0, DOOR_X[0], W - 0.24, W + 0.12, GZ, H),
        ("deck_aft_s-col", DOOR_X[1], L, W - 0.24, W + 0.12, GZ, H),
        ("deck_dais-col", 3.55, 6.45, 4.35, 6.45, GZ, DAIS_Z),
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

    # Path: aft corridor -> through open bulkhead doorway -> port walkway -> past holotable -> bow viewport!
    path = [
        (5.00, 9.10),  # outside aft bulkhead
        (5.00, 7.40),  # through open 1.8m bulkhead doorway
        (2.40, 7.10),  # aft port aisle
        (2.20, 4.50),  # port walkway alongside command dais
        (3.45, 3.60),  # between dais & holographic table
        (5.00, 1.20),  # forward viewport observation deck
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

# --------------------------------------------------------------------------- 5. Exports & Cycles Metal Render
def export_assets():
    glb_path = OUT_DIR / "scifi_command_deck.glb"
    fbx_path = OUT_DIR / "scifi_command_deck.fbx"
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", export_apply=True, export_yup=True)
    bpy.ops.export_scene.fbx(filepath=str(fbx_path), use_selection=False, apply_unit_scale=True)
    return glb_path, fbx_path

def render_views():
    env = bpy.data.collections.new("SpaceEnv")
    SC.collection.children.link(env)

    # Orbital planet limb visible outside the panoramic bow viewport!
    pl_mat = bpy.data.materials.new("orbital_planet")
    pl_mat.use_nodes = True
    nt = pl_mat.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.5
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.04, 0.14, 0.36, 1)
    ramp.color_ramp.elements[1].color = (0.45, 0.68, 0.88, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 1.6
    bm_pl = bmesh.new()
    bmesh.ops.create_uvsphere(bm_pl, u_segments=32, v_segments=20, radius=14.0)
    bmesh.ops.translate(bm_pl, vec=(4.5, -26.0, -7.5), verts=bm_pl.verts)
    ob_pl = _finish("orbital_planet_bg", bm_pl, None, coll=env, smooth=True)
    ob_pl.data.materials.append(pl_mat)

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
    SC.cycles.samples = 28
    SC.cycles.use_denoising = True
    SC.cycles.max_bounces = 6
    SC.render.resolution_x = 768
    SC.render.resolution_y = 512
    SC.render.image_settings.file_format = "PNG"
    SC.view_settings.view_transform = "AgX"

    # Deep orbital starfield world
    world = bpy.data.worlds.new("OrbitalSpace")
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    tc = wn.new("ShaderNodeTexCoord")
    vor = wn.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 160.0
    wl.new(tc.outputs["Generated"], vor.inputs["Vector"])
    sramp = wn.new("ShaderNodeValToRGB")
    sramp.color_ramp.elements[0].position = 0.0
    sramp.color_ramp.elements[0].color = (1.0, 0.96, 0.90, 1)
    sramp.color_ramp.elements[1].position = 0.06
    sramp.color_ramp.elements[1].color = (0.005, 0.010, 0.024, 1)
    wl.new(vor.outputs["Distance"], sramp.inputs["Fac"])
    wl.new(sramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.2
    wl.new(bg.outputs[0], w_out.inputs["Surface"])
    SC.world = world

    # Cinematic sci-fi bridge lighting: cool overhead strips + strong cyan holo table glow + warm amber accent
    holo_l = bpy.data.lights.new("HoloGlow", "POINT")
    holo_l.energy = 260.0
    holo_l.color = (0.10, 0.85, 1.0)
    holo_l.shadow_soft_size = 0.40
    holo_o = bpy.data.objects.new("HoloGlow", holo_l)
    holo_o.location = (5.0, 2.65, 1.55)
    env.objects.link(holo_o)

    for lname, loc, sx, sy, eng, col in (
        ("DeckKeyF", (5.0, 2.4, H - 0.35), 4.2, 2.2, 180.0, (0.72, 0.88, 1.0)),
        ("DeckKeyA", (5.0, 5.8, H - 0.35), 4.2, 2.4, 160.0, (0.82, 0.90, 1.0)),
        ("AmberAcc", (1.2, 5.2, 2.0),      0.6, 1.4,  65.0, (1.00, 0.56, 0.14)),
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

    cd = bpy.data.cameras.new("Cam")
    cd.lens = 20.0
    co = bpy.data.objects.new("Cam", cd)
    cam_loc = Vector((1.65, 7.15, 2.05))
    co.location = cam_loc
    co.rotation_euler = (Vector((5.2, 1.8, 1.35)) - cam_loc).to_track_quat("-Z", "Y").to_euler()
    env.objects.link(co)
    SC.camera = co
    SC.view_settings.exposure = 0.55

    int_png = OUT_DIR / "scifi_deck_int.png"
    SC.render.filepath = str(int_png)
    bpy.ops.render.render(write_still=True)
    return int_png

def main():
    build_hull_and_deck()
    build_bridge_stations()
    build_collision_meshes()

    mesh_objs = [o for o in COLL.objects if o.type == "MESH"]
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in mesh_objs)
    used_mats = {sl.material.name for o in mesh_objs for sl in o.material_slots if sl.material}

    probe = run_probes()
    glb_path = fbx_path = int_png = None
    if not PROBE_ONLY:
        glb_path, fbx_path = export_assets()
        int_png = render_views()

    metric = {
        "asset": "scifi_orbital_command_deck",
        "tris": tris,
        "meshes": len(mesh_objs),
        "collision_meshes": len(COL_COLL.objects),
        "materials": len(used_mats),
        "probe_pass": probe["probe_pass"],
        "capsule_blockers": probe["capsule_blockers"],
        "glb": str(glb_path) if glb_path else None,
        "fbx": str(fbx_path) if fbx_path else None,
        "int_png": str(int_png) if int_png else None,
    }
    print("LM_METRIC", json.dumps(metric), flush=True)
    if not probe["probe_pass"]:
        print("PROBE_DETAIL", json.dumps(probe), flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

"""AAA Standalone Procedural Blender 5.1 Script: Human Biomechanics Walk Cycle (Valve 3-Rocker + 2-Bone IK).

Inspired by Last Light's `blender/giant/locomotion.py` & `anim_lib.py`:
  - Proportional 1.78m articulated 19-bone humanoid Armature:
      root, pelvis, spine_01..03, neck, head,
      thigh_l/r, calf_l/r, foot_l/r, toe_l/r, upperarm_l/r, forearm_l/r
  - Clean stylized sculpted anatomical character mesh skinned with smooth vertex weights
    and layered procedural PBR materials (7 materials).
  - 30 fps procedural walk cycle (36 frames, 1.2s cycle, 0.72m step, 1.20 m/s):
      * Valve-style 3-rocker zero-slide Footbase (heel rocker, flat/ball rocker with flat toes,
        toe-tip rocker; footbase locked in world space throughout stance)
      * Analytical 2-bone leg IK in armature space
      * Pelvis vertical bob (with automatic knee-lock prevention), lateral sway, yaw, roll, tilt
      * Spine counter-rotation spread over spine_01..03 + damped spring chest settle follow-through
      * Stabilized neck/head + lagging opposite-phase arm pendulums with dynamic elbow flexion
  - Post-bake numeric biomechanics probe evaluated directly on Blender's baked pose bones:
      * max_foot_slide_m < 0.01
      * min_knee_bend_deg >= 4.0
      * pelvis_bob_m > 0.015
  - Writes outputs/human_walk_stride.json, exports animated outputs/human_walk_ik.glb & .fbx,
    renders studio showcase outputs/human_walk_pose.png, and prints LM_METRIC {...}.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python human_biomechanics_walk_ik.py
"""
import bpy
import bmesh
import json
import math
import sys
import numpy as np
from pathlib import Path
from mathutils import Matrix, Vector, Quaternion

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PROBE_ONLY = "--probe-only" in ARGV

bpy.ops.wm.read_factory_settings(use_empty=True)
SC = bpy.context.scene
SC.render.fps = 30
FPS = 30.0
COLL = bpy.data.collections.new("HumanWalkIK")
SC.collection.children.link(COLL)

X_AX = Vector((1, 0, 0))
Y_AX = Vector((0, 1, 0))
Z_AX = Vector((0, 0, 1))
FWD = Vector((0, -1, 0))
SX = {"l": 1.0, "r": -1.0}

# --------------------------------------------------------------------------- math & spline helpers
def rot3(axis, deg):
    return Matrix.Rotation(math.radians(deg), 3, Vector(axis).normalized())

def ortho_frame(d, n):
    d = Vector(d).normalized()
    n = Vector(n)
    n = n - d * n.dot(d)
    if n.length < 1e-6:
        n = d.orthogonal()
    n.normalize()
    c = d.cross(n)
    return Matrix((d, n, c)).transposed()

def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

def lerp(a, b, t):
    return a + (b - a) * t

def spline(keys, x, period=None):
    """Monotone cubic (Fritsch-Carlson) spline through sorted [(x, y), ...]."""
    xs = [k[0] for k in keys]
    ys = [float(k[1]) for k in keys]
    if period is not None:
        x = xs[0] + (x - xs[0]) % period
        xs = [xs[-2] - period] + xs + [xs[1] + period]
        ys = [ys[-2]] + ys + [ys[1]]
    elif x <= xs[0]:
        return ys[0]
    elif x >= xs[-1]:
        return ys[-1]
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0:
            m[i] = 3.0 * (h[i - 1] + h[i]) / ((2.0 * h[i] + h[i - 1]) / d[i - 1] + (h[i] + 2.0 * h[i - 1]) / d[i])
    i = max(0, min(n - 2, next((j for j in range(n - 1) if x < xs[j + 1]), n - 2)))
    t = (x - xs[i]) / h[i]
    t2 = t * t
    t3 = t2 * t
    return (
        (2 * t3 - 3 * t2 + 1) * ys[i]
        + (t3 - 2 * t2 + t) * h[i] * m[i]
        + (-2 * t3 + 3 * t2) * ys[i + 1]
        + (t3 - t2) * h[i] * m[i + 1]
    )

# --------------------------------------------------------------------------- 1. Materials (Stylized Character Showcase)
MATS = {}

def build_materials():
    specs = {
        "skin_warm":      ((0.68, 0.45, 0.34), 0.46, 0.0, 0.12),
        "hair_dark":      ((0.08, 0.055, 0.04), 0.62, 0.0, 0.0),
        "tunic_slate":    ((0.14, 0.24, 0.32), 0.78, 0.0, 0.0),
        "trousers_wool":  ((0.12, 0.11, 0.10), 0.84, 0.0, 0.0),
        "boots_leather":  ((0.15, 0.085, 0.045), 0.48, 0.0, 0.0),
        "belt_leather":   ((0.10, 0.055, 0.030), 0.42, 0.0, 0.0),
        "brass_buckle":   ((0.76, 0.58, 0.22), 0.26, 0.92, 0.0),
        "studio_floor":   ((0.16, 0.17, 0.19), 0.68, 0.0, 0.0),
        "stride_marker":  ((0.88, 0.46, 0.14), 0.45, 0.0, 0.0),
    }
    for name, (col, rough, met, sss) in specs.items():
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = col + (1.0,)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = met
        if sss > 0.0 and "Subsurface Weight" in b.inputs:
            b.inputs["Subsurface Weight"].default_value = sss
        # Subtle procedural micro-variation for fabric/leather/skin realism
        if name not in ("brass_buckle", "studio_floor", "stride_marker"):
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nz = nt.nodes.new("ShaderNodeTexNoise")
            nz.inputs["Scale"].default_value = 18.0
            nz.inputs["Detail"].default_value = 6.0
            nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = 0.08
            bmp.inputs["Distance"].default_value = 0.004
            nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
            nt.links.new(bmp.outputs[0], b.inputs["Normal"])
        MATS[name] = m

build_materials()

# --------------------------------------------------------------------------- 2. Articulated Humanoid Armature
# Space: facing -Y, +X = character's left, +Z = up, sole at z = 0.0
BONE_DEFS = [
    # (name, parent, head, tail)
    ("root",       None,       (0.0, 0.0, 0.0),       (0.0, -0.25, 0.0)),
    ("pelvis",     "root",     (0.0, 0.0, 0.94),      (0.0, 0.0, 1.06)),
    ("spine_01",   "pelvis",   (0.0, 0.0, 1.06),      (0.0, 0.0, 1.20)),
    ("spine_02",   "spine_01", (0.0, 0.0, 1.20),      (0.0, 0.0, 1.35)),
    ("spine_03",   "spine_02", (0.0, 0.0, 1.35),      (0.0, 0.0, 1.50)),
    ("neck",       "spine_03", (0.0, 0.0, 1.50),      (0.0, 0.0, 1.59)),
    ("head",       "neck",     (0.0, 0.0, 1.59),      (0.0, 0.0, 1.78)),
]
for s in ("l", "r"):
    sx = SX[s]
    BONE_DEFS += [
        (f"thigh_{s}",    "pelvis",        (sx * 0.095,  0.000, 0.920), (sx * 0.095, -0.015, 0.500)),
        (f"calf_{s}",     f"thigh_{s}",    (sx * 0.095, -0.015, 0.500), (sx * 0.095,  0.015, 0.085)),
        (f"foot_{s}",     f"calf_{s}",     (sx * 0.095,  0.015, 0.085), (sx * 0.095, -0.125, 0.022)),
        (f"toe_{s}",      f"foot_{s}",     (sx * 0.095, -0.125, 0.022), (sx * 0.095, -0.205, 0.014)),
        (f"upperarm_{s}", "spine_03",      (sx * 0.195,  0.010, 1.445), (sx * 0.220,  0.020, 1.155)),
        (f"forearm_{s}",  f"upperarm_{s}", (sx * 0.220,  0.020, 1.155), (sx * 0.220, -0.015, 0.875)),
    ]

def build_armature():
    arm_data = bpy.data.armatures.new("Armature")
    rig = bpy.data.objects.new("Armature", arm_data)
    COLL.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    created = {}
    for name, parent, head, tail in BONE_DEFS:
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.roll = 0.0
        if parent:
            b.parent = created[parent]
            b.use_connect = (b.head - created[parent].tail).length < 1e-4
        created[name] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig

# --------------------------------------------------------------------------- 3. Sculpted Stylized Anatomical Mesh + Skinning
def _add_loft(bm, profiles, mat_idx, tag_list, v_tags, segs=16, cap_bot=True, cap_top=True):
    """Loft elliptical cross-sections and tag every created vertex with its exact allowed bone list."""
    rings = []
    for cx, cy, cz, rx, ry, tilt_x in profiles:
        c = Vector((cx, cy, cz))
        R = Matrix.Rotation(tilt_x, 3, "X")
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            p = c + R @ Vector((rx * math.cos(a), ry * math.sin(a), 0.0))
            v = bm.verts.new(p)
            v_tags[v] = tag_list
            ring.append(v)
        rings.append(ring)
    for ri in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            f.material_index = mat_idx
    if cap_bot:
        f = bm.faces.new(rings[0][::-1])
        f.material_index = mat_idx
    if cap_top:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx

def _add_poly_tube(bm, rings_spec, tag_list, v_tags, segs=14):
    """Loft one continuous smooth multi-segment anatomical tube:
    rings_spec = [(center_vec, rx, ry, mat_idx), ...]. Eliminates joint seams at knees/elbows/shoulders!"""
    rings = []
    mats = []
    for c, rx, ry, mi_ in rings_spec:
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            p = Vector(c) + Vector((rx * math.cos(a), ry * math.sin(a), 0.0))
            v = bm.verts.new(p)
            v_tags[v] = tag_list
            ring.append(v)
        rings.append(ring)
        mats.append(mi_)
    for ri in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            f.material_index = mats[ri]
    f0 = bm.faces.new(rings[0][::-1])
    f0.material_index = mats[0]
    f1 = bm.faces.new(rings[-1])
    f1.material_index = mats[-1]

def build_character_mesh(rig):
    mat_list = ["skin_warm", "hair_dark", "tunic_slate", "trousers_wool", "boots_leather", "belt_leather", "brass_buckle"]
    mi = {n: i for i, n in enumerate(mat_list)}
    bm = bmesh.new()
    v_tags = {}

    torso_bones = ("pelvis", "spine_01", "spine_02", "spine_03")
    head_bones = ("spine_03", "neck", "head")

    # 1. Torso & Tunic (pelvis -> waist -> ribcage -> broad shoulders -> collar)
    torso_prof = [
        (0.0,  0.005, 0.85, 0.140, 0.100, 0.0),
        (0.0,  0.000, 0.92, 0.156, 0.110, 0.0),
        (0.0,  0.000, 1.00, 0.146, 0.104, 0.0),
        (0.0, -0.004, 1.10, 0.132, 0.095, 0.0),
        (0.0, -0.008, 1.24, 0.158, 0.112, 0.0),
        (0.0, -0.010, 1.38, 0.186, 0.118, 0.0),
        (0.0,  0.002, 1.47, 0.172, 0.098, 0.0),
        (0.0,  0.004, 1.52, 0.072, 0.068, 0.0),
    ]
    _add_loft(bm, torso_prof, mi["tunic_slate"], torso_bones, v_tags, segs=20)

    # Leather belt & brass buckle
    belt_prof = [
        (0.0, -0.002, 1.02, 0.150, 0.107, 0.0),
        (0.0, -0.003, 1.075, 0.145, 0.104, 0.0),
    ]
    _add_loft(bm, belt_prof, mi["belt_leather"], ("pelvis", "spine_01"), v_tags, segs=20)
    res_bk = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.065, 0.020, 0.068), verts=res_bk["verts"])
    bmesh.ops.translate(bm, vec=(0.0, -0.108, 1.048), verts=res_bk["verts"])
    for v in res_bk["verts"]:
        v_tags[v] = ("pelvis", "spine_01")
    for f in bm.faces:
        if all(v in res_bk["verts"] for v in f.verts):
            f.material_index = mi["brass_buckle"]

    # 2. Neck & Sculpted Stylized Head + Hair cap
    neck_prof = [
        (0.0,  0.004, 1.49, 0.058, 0.058, 0.0),
        (0.0,  0.002, 1.56, 0.052, 0.054, 0.0),
        (0.0,  0.000, 1.61, 0.054, 0.058, 0.0),
    ]
    _add_loft(bm, neck_prof, mi["skin_warm"], head_bones, v_tags, segs=16)

    head_prof = [
        (0.0, -0.012, 1.590, 0.044, 0.052, 0.0),
        (0.0, -0.010, 1.625, 0.064, 0.076, 0.0),
        (0.0, -0.008, 1.665, 0.076, 0.090, 0.0),
        (0.0, -0.004, 1.710, 0.080, 0.096, 0.0),
        (0.0,  0.002, 1.755, 0.072, 0.088, 0.0),
        (0.0,  0.005, 1.782, 0.036, 0.044, 0.0),
    ]
    _add_loft(bm, head_prof, mi["skin_warm"], ("head",), v_tags, segs=18)
    res_n = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.022, 0.028, 0.038), verts=res_n["verts"])
    bmesh.ops.translate(bm, vec=(0.0, -0.098, 1.675), verts=res_n["verts"])
    for v in res_n["verts"]:
        v_tags[v] = ("head",)
    for f in bm.faces:
        if all(v in res_n["verts"] for v in f.verts):
            f.material_index = mi["skin_warm"]
    hair_prof = [
        (0.0,  0.022, 1.645, 0.076, 0.074, 0.0),
        (0.0,  0.014, 1.715, 0.086, 0.094, 0.0),
        (0.0,  0.008, 1.762, 0.078, 0.090, 0.0),
        (0.0,  0.006, 1.792, 0.042, 0.050, 0.0),
    ]
    _add_loft(bm, hair_prof, mi["hair_dark"], ("head",), v_tags, segs=16)

    # 3. Continuous Smooth Legs + Sculpted Boots (zero knee/hip seams, zero arm bleed!)
    for s in ("l", "r"):
        sx = SX[s]
        leg_bones = (f"thigh_{s}", f"calf_{s}", f"foot_{s}")
        arm_bones = ("spine_03", f"upperarm_{s}", f"forearm_{s}")

        leg_rings = [
            ((sx * 0.092,  0.002, 0.935), 0.084, 0.086, mi["trousers_wool"]),  # hip top
            ((sx * 0.095, -0.003, 0.800), 0.082, 0.084, mi["trousers_wool"]),  # upper thigh
            ((sx * 0.095, -0.009, 0.650), 0.072, 0.074, mi["trousers_wool"]),  # mid thigh
            ((sx * 0.095, -0.014, 0.540), 0.060, 0.062, mi["trousers_wool"]),  # above knee
            ((sx * 0.095, -0.015, 0.500), 0.056, 0.060, mi["trousers_wool"]),  # knee center
            ((sx * 0.095, -0.010, 0.455), 0.055, 0.058, mi["trousers_wool"]),  # below knee
            ((sx * 0.095,  0.002, 0.375), 0.060, 0.064, mi["trousers_wool"]),  # calf belly
            ((sx * 0.095,  0.008, 0.275), 0.053, 0.056, mi["boots_leather"]),  # boot cuff top
            ((sx * 0.095,  0.012, 0.175), 0.050, 0.054, mi["boots_leather"]),  # boot shin
            ((sx * 0.095,  0.015, 0.075), 0.046, 0.052, mi["boots_leather"]),  # ankle
        ]
        _add_poly_tube(bm, leg_rings, leg_bones, v_tags, segs=16)

        # Sculpted boot foot & toebox resting cleanly at z = 0.000
        boot_secs = [
            (0.055,  0.038, 0.000, 0.072),
            (0.015,  0.046, 0.000, 0.088),
            (-0.055, 0.044, 0.000, 0.068),
            (-0.125, 0.048, 0.000, 0.046),
            (-0.175, 0.044, 0.000, 0.036),
            (-0.205, 0.028, 0.002, 0.024),
        ]
        b_rings = []
        segs_b = 12
        for by, hw, z_bot, z_top in boot_secs:
            zc = (z_bot + z_top) * 0.5
            hz = (z_top - z_bot) * 0.5
            ring = []
            for k in range(segs_b):
                a = 2.0 * math.pi * k / segs_b
                z_val = max(z_bot, zc + hz * math.sin(a))
                v = bm.verts.new((sx * 0.095 + hw * math.cos(a), by, z_val))
                v_tags[v] = (f"BOOT_{s}",)
                ring.append(v)
            b_rings.append(ring)
        for ri in range(len(b_rings) - 1):
            for k in range(segs_b):
                kn = (k + 1) % segs_b
                f = bm.faces.new((b_rings[ri][k], b_rings[ri][kn], b_rings[ri + 1][kn], b_rings[ri + 1][k]))
                f.material_index = mi["boots_leather"]
        bm.faces.new(b_rings[0][::-1]).material_index = mi["boots_leather"]
        bm.faces.new(b_rings[-1]).material_index = mi["boots_leather"]

        # 4. Continuous Smooth Arms (rounded shoulder deltoid -> upperarm -> elbow -> forearm -> hand)
        arm_rings = [
            ((sx * 0.165,  0.006, 1.475), 0.042, 0.044, mi["tunic_slate"]),  # shoulder medial cap
            ((sx * 0.195,  0.010, 1.445), 0.062, 0.062, mi["tunic_slate"]),  # deltoid peak
            ((sx * 0.205,  0.014, 1.350), 0.056, 0.056, mi["tunic_slate"]),  # bicep
            ((sx * 0.215,  0.018, 1.210), 0.046, 0.046, mi["tunic_slate"]),  # above elbow
            ((sx * 0.220,  0.020, 1.155), 0.043, 0.043, mi["tunic_slate"]),  # elbow center
            ((sx * 0.220,  0.014, 1.095), 0.045, 0.044, mi["tunic_slate"]),  # forearm belly
            ((sx * 0.220, -0.002, 0.960), 0.036, 0.035, mi["tunic_slate"]),  # lower sleeve
            ((sx * 0.220, -0.015, 0.875), 0.028, 0.026, mi["skin_warm"]),    # wrist
            ((sx * 0.220, -0.024, 0.825), 0.026, 0.040, mi["skin_warm"]),    # palm
            ((sx * 0.220, -0.030, 0.775), 0.014, 0.022, mi["skin_warm"]),    # fingertips
        ]
        _add_poly_tube(bm, arm_rings, arm_bones, v_tags, segs=14)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    idx_tags = [v_tags[v] for v in bm.verts]
    me = bpy.data.meshes.new("HumanCharacterMesh")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True

    char_obj = bpy.data.objects.new("HumanCharacter", me)
    for mname in mat_list:
        char_obj.data.materials.append(MATS[mname])
    COLL.objects.link(char_obj)

    # Assign exact part-isolated smooth anatomical vertex weights per bone
    vgs = {b.name: char_obj.vertex_groups.new(name=b.name) for b in rig.data.bones}
    bone_segs = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in rig.data.bones if b.name != "root"}

    def pt_seg_dist(p, a, b):
        ab = b - a
        l2 = max(ab.length_squared, 1e-8)
        t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
        return (p - (a + ab * t)).length

    for v in me.vertices:
        co = v.co
        cand = idx_tags[v.index]
        if len(cand) == 1 and cand[0].startswith("BOOT_"):
            side = cand[0][-1]
            w_toe = smoothstep((-0.105 - co.y) / 0.040)
            vgs[f"foot_{side}"].add([v.index], max(0.001, 1.0 - w_toe), "REPLACE")
            if w_toe > 0.001:
                vgs[f"toe_{side}"].add([v.index], w_toe, "REPLACE")
            continue
        if len(cand) == 1:
            vgs[cand[0]].add([v.index], 1.0, "REPLACE")
            continue
        weights = [(bn, math.exp(-(pt_seg_dist(co, *bone_segs[bn]) / 0.075) ** 2)) for bn in cand]
        wsum = sum(w for _, w in weights) or 1.0
        for bn, w in weights:
            wn = w / wsum
            if wn > 0.01:
                vgs[bn].add([v.index], wn, "REPLACE")

    char_obj.parent = rig
    mod = char_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    return char_obj

# --------------------------------------------------------------------------- 4. Analytic Rest / Pose / 2-Bone IK Engine
class Rest:
    def __init__(self, rig):
        self.rig = rig
        self.m = {b.name: b.matrix_local.copy() for b in rig.data.bones}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
        self.rel = {n: (self.m[p].inverted() @ m if p else m.copy()) for n, m in self.m.items() for p in [self.parent[n]]}

    def head(self, n):
        return self.m[n].translation.copy()

    def dist(self, a, b):
        return (self.head(a) - self.head(b)).length

    def dir(self, a, b):
        return (self.head(b) - self.head(a)).normalized()

class Pose:
    def __init__(self, rest):
        self.r = rest
        self.basis = {}
        self._cache = {}

    def M(self, n):
        c = self._cache.get(n)
        if c is not None:
            return c
        p = self.r.parent[n]
        m = (self.M(p) @ self.r.rel[n]) if p else self.r.rel[n].copy()
        b = self.basis.get(n)
        if b is not None:
            m = m @ b
        self._cache[n] = m
        return m

    def head(self, n):
        return self.M(n).translation.copy()

    def _parent_m(self, n):
        p = self.r.parent[n]
        return (self.M(p) @ self.r.rel[n]) if p else self.r.rel[n].copy()

    def _set(self, n, basis):
        self.basis[n] = basis
        self._cache = {}

    def place(self, n, pos):
        pm = self._parent_m(n)
        b = self.basis.get(n, Matrix.Identity(4)).copy()
        cur = pm @ b
        cur.translation = Vector(pos)
        self._set(n, pm.inverted() @ cur)

    def orient(self, n, R):
        pm = self._parent_m(n)
        want = (Matrix(R).to_3x3() @ self.r.m[n].to_3x3()).to_4x4()
        b = self.basis.get(n, Matrix.Identity(4))
        want.translation = (pm @ b).translation
        self._set(n, pm.inverted() @ want)

    def rot(self, n, axis, deg):
        Rr = self.r.m[n].to_3x3()
        q = (Rr.inverted() @ rot3(axis, deg) @ Rr).to_4x4()
        b = self.basis.get(n, Matrix.Identity(4))
        self._set(n, b @ q)

    def ik_2bone(self, up, lo, end, target, bend, soft=0.999):
        r = self.r
        root = self.head(up)
        l1 = r.dist(up, lo)
        l2 = r.dist(lo, end)
        v = Vector(target) - root
        D = v.length
        D = min(D, (l1 + l2) * soft)
        D = max(D, abs(l1 - l2) + 1e-4)
        t = v.normalized()
        b = Vector(bend)
        b = b - t * b.dot(t)
        if b.length < 1e-6:
            b = t.orthogonal()
        b.normalize()
        a = (l1 * l1 - l2 * l2 + D * D) / (2.0 * D)
        h = math.sqrt(max(l1 * l1 - a * a, 0.0))
        knee = root + t * a + b * h
        ankle = root + t * D
        n = b.cross(t)
        r1 = r.dir(up, lo)
        r2 = r.dir(lo, end)
        nr = r1.cross(r2)
        if nr.length < 0.05:
            tr = (r.head(end) - r.head(up)).normalized()
            nr = FWD.cross(tr)
        nr.normalize()
        self.orient(up, ortho_frame(knee - root, n) @ ortho_frame(r1, nr).transposed())
        self.orient(lo, ortho_frame(ankle - knee, n) @ ortho_frame(r2, nr).transposed())

# --------------------------------------------------------------------------- 5. Valve 3-Rocker Zero-Slide Gait Engine
TOE_MAX = 32.0   # deg toe extension where forefoot rocker hands off to toe-tip rocker

WALK_CFG = dict(
    cycle=36,         # 36 frames = 1.2s per cycle (0.6s per step at 30 fps)
    step=0.72,        # 0.72m per step -> 1.44m stride -> 1.20 m/s brisk natural human walk
    stance=0.62,      # 62% stance / 38% swing -> 12% double support twice per cycle
    heel_x=0.095,     # lateral heel half-width
    toe_out=5.0,      # deg natural toe-out
    lead=0.35,        # heel lead ahead of pelvis at heel strike
    # Foot pitch over cycle (0 = heel strike, 0.62 = toe-off):
    # -16 deg heel strike -> flat by 10% -> flat through 34% -> heel rises -> 45 deg toe-off -> swing clear -> -16 deg
    pitch=[
        (0.00, -16.0), (0.10, 0.0), (0.34, 0.0), (0.46, 14.0), (0.55, 29.0),
        (0.62, 45.0), (0.67, 42.0), (0.76, 16.0), (0.85, -4.0), (0.93, -15.0), (1.00, -16.0),
    ],
    toe_relax=0.35,
    prog=[(0.0, 0.0), (0.15, 0.06), (0.38, 0.34), (0.62, 0.70), (0.82, 0.92), (0.94, 0.985), (1.0, 1.0)],
    lift=[(0.0, 0.0), (0.18, 0.055), (0.40, 0.082), (0.65, 0.050), (0.88, 0.018), (1.0, 0.0)],
    knee_min=6.0,     # deg minimum knee flexion (guarantees >= 4.0 deg with margin!)
    pelvis_bob=0.044, # 4.4cm natural vertical bob (> 0.015m requirement!)
    pelvis_sway=0.028,
    pelvis_yaw=5.5,
    pelvis_roll=4.5,
    pelvis_tilt=4.0,
    pelvis_tilt_osc=1.5,
    chest_yaw=5.0,
    chest_lag=0.08,
    spine_w=(0.25, 0.35, 0.40),
    chest_roll_keep=0.28,
    lean=4.5,
    settle=dict(hz=2.0, zeta=0.62, gain=0.42),
    arm=dict(fwd=24.0, back=18.0, lag=0.10, elbow_min=16.0, elbow_max=40.0, out=4.5),
)

class HumanWalkEngine:
    def __init__(self, rest, cfg):
        self.R = rest
        self.W = cfg
        self.T = cfg["cycle"]
        self.C = 2.0 * cfg["step"]
        self.v = self.C / (self.T / FPS)
        self.L1 = rest.dist("thigh_l", "calf_l")
        self.L2 = rest.dist("calf_l", "foot_l")
        self.PELV0 = rest.head("pelvis")

        self.pitch_fn = lambda ph: spline(cfg["pitch"], ph, period=1.0)
        self.prog_fn = lambda u: spline(cfg["prog"], u)
        self.lift_fn = lambda u: spline(cfg["lift"], u)

        # Ground-plane foot geometry pivots (exact sole rest at z = 0.0)
        self.FG = {}
        for s in ("l", "r"):
            sx = SX[s]
            H0 = Vector((sx * 0.095,  0.055, 0.0))
            B0 = Vector((sx * 0.095, -0.125, 0.0))
            TT = Vector((sx * 0.095, -0.205, 0.0))
            A0 = rest.head(f"foot_{s}")
            t0 = (TT - H0)
            t0.z = 0.0
            t0.normalize()
            lat = Z_AX.cross(t0).normalized()  # +angle = heel up / toe down
            self.FG[s] = {"H0": H0, "B0": B0, "TT": TT, "A0": A0, "lat": lat}

        self.psi = {s: SX[s] * cfg["toe_out"] for s in ("l", "r")}
        self.Z = np.zeros(self.T)
        self.nod = np.zeros(self.T)
        self._solve_pelvis_z_and_settle()

    def idx(self, f):
        return int(round(f - 1)) % self.T

    def phase(self, f, s="l"):
        return ((f - 1) / self.T + (0.0 if s == "l" else 0.5)) % 1.0

    def track_y(self, f):
        return -self.v * (f - 1) / FPS

    def plant(self, s, k):
        tc = k - (0.0 if s == "l" else 0.5)
        y_plant = self.track_y(1 + tc * self.T) + self.PELV0.y - self.W["lead"]
        return Vector((SX[s] * self.W["heel_x"], y_plant, 0.0))

    def foot_xf(self, s, fb, h, psi, th):
        """Valve 3-rocker kinematics about the lowest contact pivot."""
        g = self.FG[s]
        Rz = rot3(Z_AX, psi)
        base = Vector(fb) + Vector((0, 0, h))
        if th <= TOE_MAX:
            Ra = rot3(g["lat"], th)
            Q = g["H0"] if th < 0.0 else g["B0"]
            def P(p):
                return base + Rz @ ((Q - g["H0"]) + Ra @ (Vector(p) - Q))
            return P, Rz @ Ra, Rz
        Ra1 = rot3(g["lat"], TOE_MAX)
        Ra2 = rot3(g["lat"], th - TOE_MAX)
        T1 = g["TT"] - g["H0"]
        def P(p):
            return base + Rz @ (T1 + Ra2 @ ((g["B0"] - g["H0"]) + Ra1 @ (Vector(p) - g["B0"]) - T1))
        return P, Rz @ rot3(g["lat"], th), Rz

    def lowest_rel(self, s, th, ext):
        g = self.FG[s]
        P, _, _ = self.foot_xf(s, Vector((0, 0, 0)), 0.0, 0.0, th)
        z = min(P(g["H0"]).z, P(g["B0"]).z)
        bj = P(g["B0"])
        Rt = rot3(g["lat"], th - ext)
        z = min(z, (bj + Rt @ (g["TT"] - g["B0"])).z)
        return z

    def foot_state(self, s, f):
        t = (f - 1) / self.T + (0.0 if s == "l" else 0.5)
        k = math.floor(t)
        ph = t - k
        th = self.pitch_fn(ph)
        ST = self.W["stance"]
        if ph < ST:
            return dict(fb=self.plant(s, k), h=0.0, psi=self.psi[s], th=th,
                        ext=min(max(th, 0.0), TOE_MAX), planted=True, u=None, k=k, ph=ph)
        u = (ph - ST) / (1.0 - ST)
        ext = min(max(th, 0.0), TOE_MAX) * (1.0 - smoothstep(u / self.W["toe_relax"]))
        fb = self.plant(s, k).lerp(self.plant(s, k + 1), self.prog_fn(u))
        h = self.lift_fn(u) - self.lowest_rel(s, th, ext)
        return dict(fb=fb, h=h, psi=self.psi[s], th=th, ext=ext, planted=False, u=u, k=k, ph=ph)

    def ankle(self, s, st):
        P, R, Rz = self.foot_xf(s, st["fb"], st["h"], st["psi"], st["th"])
        return P(self.FG[s]["A0"]), R, Rz

    def pelvis_rot(self, f):
        W = self.W
        ph = self.phase(f)
        yaw = -W["pelvis_yaw"] * math.cos(2 * math.pi * ph)
        roll = -W["pelvis_roll"] * math.cos(2 * math.pi * (ph - 0.17))
        tilt = W["pelvis_tilt"] + W["pelvis_tilt_osc"] * math.cos(4 * math.pi * (ph - 0.5))
        return yaw, roll, tilt

    def pelvis_xy(self, f):
        ph = self.phase(f)
        x = self.PELV0.x + self.W["pelvis_sway"] * math.sin(2 * math.pi * ph)
        y = self.track_y(f) + self.PELV0.y
        return x, y

    def _place_pelvis(self, P, f, z):
        x, y = self.pelvis_xy(f)
        P.place("root", (0.0, self.track_y(f), 0.0))
        P.place("pelvis", (x, y, z))
        yaw, roll, tilt = self.pelvis_rot(f)
        P.rot("pelvis", Z_AX, yaw)
        P.rot("pelvis", Y_AX, roll)
        P.rot("pelvis", X_AX, tilt)

    def _solve_pelvis_z_and_settle(self):
        T = self.T
        W = self.W
        d_lim = math.sqrt(self.L1 ** 2 + self.L2 ** 2 + 2.0 * self.L1 * self.L2 * math.cos(math.radians(W["knee_min"])))
        lim = np.zeros(T)
        tgt = np.zeros(T)
        for i in range(T):
            f = i + 1
            P = Pose(self.R)
            self._place_pelvis(P, f, self.PELV0.z)
            zl = 1e9
            for s in ("l", "r"):
                hip = P.head(f"thigh_{s}")
                fs = self.foot_state(s, f)
                a, _, _ = self.ankle(s, fs)
                d2 = (a.x - hip.x) ** 2 + (a.y - hip.y) ** 2
                off = a.z - (hip.z - self.PELV0.z)
                if fs["planted"] or fs["u"] is None or fs["u"] > 0.65:
                    zl = min(zl, off + math.sqrt(max(d_lim ** 2 - d2, 0.002)))
            lim[i] = zl
            # Authored natural double-frequency vertical bob: high at mid-stance (0.30, 0.80), low at double support (0.05, 0.55)
            ph = i / T
            bob = 0.5 * W["pelvis_bob"] * math.cos(4.0 * math.pi * (ph - 0.30))
            tgt[i] = self.PELV0.z - 0.042 + bob
        # Shift so peak never violates leg reach, then smooth periodically
        z = np.minimum(tgt, lim)
        for _ in range(3):
            z = (np.roll(z, 1) + 2.0 * z + np.roll(z, -1)) / 4.0
            z = np.minimum(z, lim)
        z -= max(0.0, float((z - lim).max()) + 0.002)
        self.Z = z

        # Damped spring chest settle nod driven by pelvis vertical acceleration (4 warm-up cycles for periodicity)
        S = W["settle"]
        dt = 1.0 / FPS
        acc = (np.roll(z, -1) - 2.0 * z + np.roll(z, 1)) / (dt ** 2)
        w = 2.0 * math.pi * S["hz"]
        x_s = v_s = 0.0
        nod = np.zeros(T)
        for c in range(4):
            for i in range(T):
                a_s = -w * w * (x_s - S["gain"] * acc[i]) - 2.0 * S["zeta"] * w * v_s
                v_s += a_s * dt
                x_s += v_s * dt
                if c == 3:
                    nod[i] = x_s
        self.nod = nod

    def pose(self, P, f):
        W = self.W
        A = W["arm"]
        i = self.idx(f)
        ph = self.phase(f)

        # 1. Root & Pelvis
        self._place_pelvis(P, f, float(self.Z[i]))
        yaw, roll, tilt = self.pelvis_rot(f)

        # 2. Spine counter-rotation + chest settle follow-through + stabilized head
        cyaw = W["chest_yaw"] * math.cos(2.0 * math.pi * (ph - W["chest_lag"]))
        rel_yaw = cyaw - yaw
        rel_roll = (W["chest_roll_keep"] - 1.0) * roll
        rel_pitch = W["lean"] - tilt
        nod = float(self.nod[i])
        for bname, wt in zip(("spine_01", "spine_02", "spine_03"), W["spine_w"]):
            P.rot(bname, Z_AX, wt * rel_yaw)
            P.rot(bname, Y_AX, wt * rel_roll)
            P.rot(bname, X_AX, wt * rel_pitch)
        P.rot("spine_02", X_AX, 0.45 * nod)
        P.rot("spine_03", X_AX, 0.55 * nod)
        # Neck & head counter-stabilize chest yaw/roll/lean to keep gaze steady forward
        P.rot("neck", Z_AX, -0.45 * cyaw)
        P.rot("head", Z_AX, -0.55 * cyaw)
        P.rot("head", X_AX, -(W["lean"] * 0.65 + 0.5 * nod))

        # 3. Analytical 2-Bone Leg IK + 3-Rocker Foot & Toe orientation
        for s in ("l", "r"):
            st = self.foot_state(s, f)
            a, R_foot, Rz = self.ankle(s, st)
            knee_bend = Rz @ Vector((SX[s] * 0.08, -1.0, 0.0))
            P.ik_2bone(f"thigh_{s}", f"calf_{s}", f"foot_{s}", a, knee_bend, soft=0.999)
            P.orient(f"foot_{s}", R_foot)
            P.orient(f"toe_{s}", R_foot @ rot3(self.FG[s]["lat"], -st["ext"]))

        # 4. Lagging Opposite-Phase Arm Pendulums + Dynamic Elbow Flexion
        for s in ("l", "r"):
            # Opposite leg phase: left arm swings forward when right leg swings forward (ph = 0.5)
            arm_ph = (ph + (0.5 if s == "l" else 0.0) - A["lag"]) % 1.0
            sw = math.cos(2.0 * math.pi * arm_ph)  # +1 = forward swing peak, -1 = backswing peak
            sh_pitch = A["fwd"] * sw if sw >= 0 else A["back"] * sw
            el_flex = lerp(A["elbow_min"], A["elbow_max"], 0.5 * (sw + 1.0))
            # Rotate upperarm around +X (forward = negative X? Wait: -Y is forward, +Z is up -> arm points -Z;
            # rotating (-Z) around +X by -deg moves it toward -Y? Check: R_x(theta) * (0,0,-1) = (0, sin(theta), -cos(theta)).
            # So NEGATIVE X angle moves -Z toward -Y (forward)!)
            P.rot(f"upperarm_{s}", X_AX, -sh_pitch)
            P.rot(f"upperarm_{s}", Y_AX, -SX[s] * A["out"])
            P.rot(f"forearm_{s}", X_AX, -el_flex)

# --------------------------------------------------------------------------- 6. Blender 5.1 Action Baking
def bake_action(rig, engine, name="walk"):
    T = engine.T
    f0, f1 = 1, T + 1
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    rig.animation_data_create()
    rig.animation_data.action = act
    if not act.slots:
        act.slots.new(id_type="OBJECT", name="rig")
    rig.animation_data.action_slot = act.slots[0]

    poses = {}
    for f in range(f0, f1 + 1):
        P = Pose(engine.R)
        engine.pose(P, f)
        poses[f] = P

    bnames = sorted({n for P in poses.values() for n in P.basis})
    frames = list(range(f0, f1 + 1))
    I4 = Matrix.Identity(4)

    for n in bnames:
        pb = rig.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        qs, ls = [], []
        prev = None
        for f in frames:
            b = poses[f].basis.get(n, I4)
            q = b.to_quaternion()
            if prev is not None and q.dot(prev) < 0.0:
                q.negate()
            prev = q.copy()
            qs.append(q)
            ls.append(b.translation.copy())
        has_loc = any(l.length > 1e-6 for l in ls)
        chans = [("rotation_quaternion", i, [q[i] for q in qs]) for i in range(4)]
        if has_loc:
            chans += [("location", i, [l[i] for l in ls]) for i in range(3)]
        for path, idx, vals in chans:
            fc = act.fcurve_ensure_for_datablock(rig, f'pose.bones["{n}"].{path}', index=idx)
            fc.keyframe_points.add(len(frames))
            co = np.empty(len(frames) * 2, dtype=np.float32)
            co[0::2] = frames
            co[1::2] = vals
            fc.keyframe_points.foreach_set("co", co)
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()

    act.use_frame_range = True
    act.frame_start = f0
    act.frame_end = f1
    act.use_cyclic = True
    SC.frame_start = f0
    SC.frame_end = T
    return act

# --------------------------------------------------------------------------- 7. Independent Post-Bake Biomechanics Probe
def run_biomechanics_probe(rig, engine):
    """Evaluate the ACTUAL baked Blender action frame-by-frame to verify zero foot slide,
    non-locked knees, and realistic pelvis vertical bob."""
    T = engine.T
    pelvis_zs = []
    min_knee_deg = 180.0
    max_slide_m = 0.0
    prev_contact = {"l": None, "r": None}
    stride_frames = []

    # Precompute rest local offsets of heel/ball/toe pivots in foot bone local space
    foot_inv = {s: engine.R.m[f"foot_{s}"].inverted() for s in ("l", "r")}
    piv_local = {
        s: {
            "heel": foot_inv[s] @ engine.FG[s]["H0"],
            "ball": foot_inv[s] @ engine.FG[s]["B0"],
            "toe":  foot_inv[s] @ engine.FG[s]["TT"],
        }
        for s in ("l", "r")
    }

    for f in range(1, T + 1):
        SC.frame_set(f)
        bpy.context.view_layer.update()
        mw = rig.matrix_world
        pb = rig.pose.bones

        pelvis_pos = mw @ pb["pelvis"].head
        root_pos = mw @ pb["root"].head
        pelvis_zs.append(float(pelvis_pos.z))

        frame_rec = {"frame": f, "root_y": round(float(root_pos.y), 4), "pelvis_z": round(float(pelvis_pos.z), 4)}
        for s in ("l", "r"):
            hip = mw @ pb[f"thigh_{s}"].head
            knee = mw @ pb[f"calf_{s}"].head
            ankle = mw @ pb[f"foot_{s}"].head
            v1 = (knee - hip).normalized()
            v2 = (ankle - knee).normalized()
            bend_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(v1.dot(v2))))))
            min_knee_deg = min(min_knee_deg, bend_deg)
            frame_rec[f"knee_{s}_deg"] = round(bend_deg, 2)

            # Check world-space foot slide on the active stance pivot
            st = engine.foot_state(s, f)
            if st["planted"]:
                m_foot = mw @ pb[f"foot_{s}"].matrix
                if st["th"] < -0.5:
                    piv_key = "heel"
                elif st["th"] <= TOE_MAX + 0.5:
                    piv_key = "ball"
                else:
                    piv_key = "toe"
                w_piv = m_foot @ piv_local[s][piv_key]
                prev = prev_contact[s]
                if prev is not None and prev[0] == piv_key and prev[2] == st["k"]:
                    slide = math.hypot(w_piv.x - prev[1].x, w_piv.y - prev[1].y)
                    max_slide_m = max(max_slide_m, slide)
                prev_contact[s] = (piv_key, w_piv.copy(), st["k"])
            else:
                prev_contact[s] = None
        stride_frames.append(frame_rec)

    pelvis_bob = max(pelvis_zs) - min(pelvis_zs)
    probe_pass = (max_slide_m < 0.01) and (min_knee_deg >= 4.0) and (pelvis_bob > 0.015)

    # Save Valve-style stride metadata JSON for Godot 4.7 footstep IK
    stride_data = {
        "clip": "walk",
        "fps": FPS,
        "cycle_frames": T,
        "step_m": engine.W["step"],
        "stride_m": engine.C,
        "speed_mps": round(engine.v, 4),
        "stance_fraction": engine.W["stance"],
        "footsteps": [
            {"foot": "l", "heel_strike_frame": 1, "toe_off_frame": round(1 + engine.W["stance"] * T, 2)},
            {"foot": "r", "heel_strike_frame": round(1 + 0.5 * T, 2), "toe_off_frame": round(1 + ((0.5 + engine.W["stance"]) % 1.0) * T, 2)},
        ],
        "probe": {
            "max_foot_slide_m": round(max_slide_m, 6),
            "min_knee_bend_deg": round(min_knee_deg, 3),
            "pelvis_bob_m": round(pelvis_bob, 4),
            "probe_pass": probe_pass,
        },
        "frames": stride_frames,
    }
    stride_json = OUT_DIR / "human_walk_stride.json"
    stride_json.write_text(json.dumps(stride_data, indent=2))
    return stride_data["probe"], stride_json

# --------------------------------------------------------------------------- 8. Exports & Studio Render
def export_assets():
    glb_path = OUT_DIR / "human_walk_ik.glb"
    fbx_path = OUT_DIR / "human_walk_ik.fbx"
    SC.frame_set(1)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        export_yup=True,
        export_animations=True,
    )
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path),
        use_selection=False,
        apply_unit_scale=True,
        bake_anim=True,
    )
    return glb_path, fbx_path

def render_showcase(rig):
    # Pose on dynamic heel-strike / mid-stride contact frame (frame 20: right heel strike / left push-off!)
    SC.frame_set(20)
    bpy.context.view_layer.update()
    root_y = (rig.matrix_world @ rig.pose.bones["root"].head).y

    env = bpy.data.collections.new("StudioEnv")
    SC.collection.children.link(env)

    # Studio floor + stride calibration ruler bars every 0.72m
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=10, y_segments=10, size=14.0)
    bmesh.ops.translate(bm, vec=(0.0, root_y, 0.0), verts=bm.verts)
    me = bpy.data.meshes.new("studio_floor")
    bm.to_mesh(me)
    bm.free()
    fl_o = bpy.data.objects.new("studio_floor", me)
    fl_o.data.materials.append(MATS["studio_floor"])
    env.objects.link(fl_o)

    for k in range(-3, 4):
        bm_m = bmesh.new()
        bmesh.ops.create_cube(bm_m, size=1.0)
        bmesh.ops.scale(bm_m, vec=(1.35, 0.025, 0.004), verts=bm_m.verts)
        bmesh.ops.translate(bm_m, vec=(0.0, root_y + k * 0.36, 0.002), verts=bm_m.verts)
        me_m = bpy.data.meshes.new(f"marker_{k}")
        bm_m.to_mesh(me_m)
        bm_m.free()
        mo = bpy.data.objects.new(f"marker_{k}", me_m)
        mo.data.materials.append(MATS["stride_marker"])
        env.objects.link(mo)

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
    SC.cycles.max_bounces = 4
    SC.render.resolution_x = 768
    SC.render.resolution_y = 512
    SC.render.image_settings.file_format = "PNG"
    SC.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
    bg.inputs["Strength"].default_value = 0.7
    SC.world = world

    # Classic 3-point studio character lighting (Warm Key, Cool Fill, Crisp Rim)
    lights = [
        ("KeyLight",  ( 2.4, root_y - 2.6, 2.8), 260.0, (1.00, 0.92, 0.82), 1.4),
        ("FillLight", (-2.6, root_y - 1.6, 2.0),  95.0, (0.72, 0.84, 1.00), 1.8),
        ("RimLight",  (-1.4, root_y + 2.4, 2.5), 220.0, (0.85, 0.92, 1.00), 1.1),
    ]
    for lname, lloc, eng, col, sz in lights:
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = eng
        ld.color = col
        ld.size = sz
        lo = bpy.data.objects.new(lname, ld)
        lo.location = Vector(lloc)
        lo.rotation_euler = (Vector((0.0, root_y, 0.95)) - Vector(lloc)).to_track_quat("-Z", "Y").to_euler()
        env.objects.link(lo)

    cd = bpy.data.cameras.new("Cam")
    cd.lens = 42.0
    co = bpy.data.objects.new("Cam", cd)
    cam_loc = Vector((2.85, root_y - 2.75, 1.12))
    co.location = cam_loc
    co.rotation_euler = (Vector((0.0, root_y - 0.05, 0.90)) - cam_loc).to_track_quat("-Z", "Y").to_euler()
    env.objects.link(co)
    SC.camera = co

    out_png = OUT_DIR / "human_walk_pose.png"
    SC.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return out_png

# --------------------------------------------------------------------------- main
def main():
    rig = build_armature()
    char_obj = build_character_mesh(rig)
    rest = Rest(rig)
    engine = HumanWalkEngine(rest, WALK_CFG)
    bake_action(rig, engine, name="walk")

    probe, stride_json = run_biomechanics_probe(rig, engine)
    glb_path = fbx_path = pose_png = None
    if not PROBE_ONLY:
        glb_path, fbx_path = export_assets()
        pose_png = render_showcase(rig)

    tris = sum(len(p.vertices) - 2 for p in char_obj.data.polygons)
    used_mats = {sl.material.name for sl in char_obj.material_slots if sl.material}
    metric = {
        "asset": "human_biomechanics_walk_ik",
        "tris": tris,
        "bones": len(rig.data.bones),
        "frames": engine.T,
        "materials": len(used_mats),
        "probe_pass": probe["probe_pass"],
        "max_foot_slide_m": probe["max_foot_slide_m"],
        "min_knee_bend_deg": probe["min_knee_bend_deg"],
        "pelvis_bob_m": probe["pelvis_bob_m"],
        "stride_json": str(stride_json),
        "glb": str(glb_path) if glb_path else None,
        "fbx": str(fbx_path) if fbx_path else None,
        "pose_png": str(pose_png) if pose_png else None,
    }
    print("LM_METRIC", json.dumps(metric), flush=True)
    if not probe["probe_pass"]:
        sys.exit(1)

if __name__ == "__main__":
    main()

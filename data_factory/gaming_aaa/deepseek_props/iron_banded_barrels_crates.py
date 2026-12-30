import bpy, bmesh, json, math, random
from pathlib import Path
from mathutils import Vector, Euler

bpy.ops.wm.read_factory_settings(use_empty=True)
NAME = "iron_banded_barrels_crates"
OUT_DIR = Path("/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_factory/gaming_aaa/deepseek_props/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = random.Random(11)


def new_mat(name, col, rough, metal, nscale=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (col[0], col[1], col[2], 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if nscale > 0.0:
        tex = nt.nodes.new("ShaderNodeTexNoise"); tex.inputs["Scale"].default_value = nscale
        tex.inputs["Detail"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        e = ramp.color_ramp.elements
        e[0].position = 0.34; e[1].position = 0.76
        e[0].color = (col[0]*0.55, col[1]*0.55, col[2]*0.55, 1.0)
        e[1].color = (min(1.0, col[0]*1.45), min(1.0, col[1]*1.45), min(1.0, col[2]*1.45), 1.0)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


M_OAK = new_mat("Oak_Wood", (0.44, 0.28, 0.13), 0.62, 0.0, 16.0)
M_DARK = new_mat("Lid_Wood", (0.25, 0.15, 0.075), 0.70, 0.0, 22.0)
M_IRON = new_mat("Iron_Hoop", (0.145, 0.135, 0.125), 0.42, 0.92, 30.0)
M_SACK = new_mat("Burlap_Sack", (0.63, 0.52, 0.34), 0.93, 0.0, 42.0)
M_ROPE = new_mat("Rope_Hemp", (0.55, 0.42, 0.22), 0.86, 0.0, 36.0)
MATS = [M_OAK, M_DARK, M_IRON, M_SACK, M_ROPE]


def finalize(bm, name, mats, smooth=False, bevel=0.0):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect='EDGES',
                        clamp_overlap=True, profile=0.5)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for m in mats: ob.data.materials.append(m)
    if smooth:
        for p in me.polygons: p.use_smooth = True
    return ob


def box(bm, cx, cy, cz, dx, dy, dz, mi=0):
    vs = [bm.verts.new((cx+sx*dx*0.5, cy+sy*dy*0.5, cz+sz*dz*0.5))
          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    F = [(0,1,3,2),(4,6,7,5),(0,1,5,4),(2,6,7,3),(0,2,6,4),(1,5,7,3)]
    for f in F:
        bm.faces.new([vs[i] for i in f]).material_index = mi


def ring(bm, R, z, half_h, half_w, segs=24, mi=2):
    rows = []
    for i in range(segs):
        a = 2*math.pi*i/segs; ca, sa = math.cos(a), math.sin(a)
        q = [(R-half_w, z-half_h), (R+half_w, z-half_h), (R+half_w, z+half_h), (R-half_w, z+half_h)]
        rows.append([bm.verts.new((r*ca, r*sa, zz)) for r, zz in q])
    for i in range(segs):
        A = rows[i]; B = rows[(i+1) % segs]
        for k in range(4):
            bm.faces.new((A[k], A[(k+1) % 4], B[(k+1) % 4], B[k])).material_index = mi


def make_barrel(cx, cy, seed, rotz):
    rnd = random.Random(seed)
    H, r_mid, r_end, th = 1.06, 0.37, 0.295, 0.036
    N, ZS = 16, 6
    prof = lambda z: r_end + (r_mid - r_end) * math.sin(math.pi * z / H)
    bm = bmesh.new()
    for i in range(N):
        a0 = 2*math.pi*i/N + 0.013; a1 = 2*math.pi*(i+1)/N - 0.013
        rows = []
        for j in range(ZS+1):
            z = H*j/ZS; ro = prof(z); ri = ro - th*(0.88 + 0.24*rnd.random())
            P = lambda a, r: bm.verts.new((r*math.cos(a), r*math.sin(a), z))
            rows.append([P(a0, ri), P(a0, ro), P(a1, ro), P(a1, ri)])
        for j in range(ZS):
            A, B = rows[j], rows[j+1]
            for k in range(4):
                bm.faces.new((A[k], A[(k+1) % 4], B[(k+1) % 4], B[k])).material_index = 0
        bm.faces.new(rows[0]).material_index = 0
        bm.faces.new(list(reversed(rows[-1]))).material_index = 0
    # iron hoops
    for z in (0.09, H*0.42, H*0.72, H*0.955):
        ring(bm, prof(z) + 0.014, z, 0.036, 0.012, 24, 2)
    # lids
    for z, r, d in ((0.015, prof(0.0)-th-0.004, 0.028), (H-0.015, prof(H)-th-0.004, 0.028)):
        tmp = bmesh.new()
        bmesh.ops.create_cone(tmp, cap_ends=True, cap_tris=False, segments=24,
                              radius1=r, radius2=r, depth=d)
        for v in tmp.verts: v.co.z += z
        me = bpy.data.meshes.new("tmp"); tmp.to_mesh(me); tmp.free()
        # merge via from_mesh into main bm
        before = set(bm.faces)
        bm.from_mesh(me)
        for f in bm.faces:
            if f not in before: f.material_index = 1
        bpy.data.meshes.remove(me)
    # bung plug
    box(bm, 0.0, prof(H)-0.10, H + 0.012, 0.075, 0.075, 0.045, 2)
    ob = finalize(bm, "Barrel_%d" % seed, [M_OAK, M_DARK, M_IRON])
    ob.location = (cx, cy, 0.0); ob.rotation_euler = (0, 0, rotz)
    return ob


def add_crate(bm, cx, cy, w, d, h, mi=0):
    th, slat, gap = 0.032, 0.088, 0.020
    n = max(2, int((h - 0.02) // (slat + gap)))
    for i in range(n):
        cz = 0.012 + i*(slat + gap) + slat/2
        for s in (-1, 1):
            box(bm, cx, cy + s*(d/2 - th/2), cz, w, th, slat, mi)
            box(bm, cx + s*(w/2 - th/2), cy, cz, th, d, slat, mi)
    cw = 0.078
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(bm, cx + sx*(w/2 - th - cw/2 + 0.004), cy + sy*(d/2 - th - cw/2 + 0.004),
                h/2, cw, cw, h - 0.028, mi)
    nt = 4; sw = (w - 0.05)/nt
    for i in range(nt):
        xo = -(w - 0.05)/2 + sw*(i + 0.5)
        box(bm, cx + xo, cy, h - th/2, sw - 0.014, d - 0.035, th, mi)
        box(bm, cx + xo, cy, th/2, sw - 0.014, d - 0.035, th, mi)


def uvsphere(bm, r, u=18, v=11):
    try:
        bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r)
    except TypeError:
        bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, diameter=r)


def add_sack(bm, cx, cy, cz, sc, rotz, tilt, seed):
    rnd = random.Random(seed)
    before = set(bm.verts)
    uvsphere(bm, 1.0, 18, 11)
    new = [v for v in bm.verts if v not in before]
    R = Euler((tilt, 0, rotz), 'XYZ').to_matrix()
    for v in new:
        p = Vector((v.co.x*sc[0], v.co.y*sc[1], v.co.z*sc[2]))
        p.z += 0.055*math.sin(v.co.x*3.0 + seed)
        v.co = R @ p + Vector((cx, cy, cz))
    # tied neck
    before2 = set(bm.verts)
    uvsphere(bm, 0.085, 12, 7)
    for v in [v for v in bm.verts if v not in before2]:
        p = Vector((v.co.x*1.0, v.co.y*1.0, v.co.z*1.35))
        v.co = R @ (p + Vector((0.0, 0.0, sc[2]*0.92))) + Vector((cx, cy, cz))
    for f in bm.faces:
        f.material_index = 3 if f.verts[0].co.z < cz + sc[2]*0.95 else 4


objs = []
for i, (bx, by, rs) in enumerate([(-0.62, -0.55, 1.0), (0.42, -0.42, 2.0), (-0.10, 0.62, 3.0)]):
    objs.append(make_barrel(bx, by, i + 1, rng.uniform(0, 6.28)))

cbm = bmesh.new()
add_crate(cbm, 1.42, -0.28, 0.86, 0.74, 0.56)
add_crate(cbm, 1.30, 0.92, 0.64, 0.60, 0.46)
objs.append(finalize(cbm, "Shipping_Crates", [M_OAK], bevel=0.007))

sbm = bmesh.new()
for k, (sx, sy, rz, tl) in enumerate([(0.10, -1.02, 0.5, 0.14), (0.78, -0.95, 2.1, -0.10),
                                      (1.95, 0.35, 1.2, 0.2), (0.05, 1.55, 0.9, -0.16)]):
    add_sack(sbm, sx, sy, 0.165 + 0.02*k % 0.05, (0.30, 0.24, 0.165), rz, tl, k + 5)
objs.append(finalize(sbm, "Grain_Sacks", [M_OAK, M_DARK, M_IRON, M_SACK, M_ROPE], smooth=True))

bpy.context.view_layer.update()
total_tris = 0; mesh_cnt = 0
for ob in bpy.data.objects:
    if ob.type == 'MESH':
        mesh_cnt += 1
        ob.data.calc_loop_triangles()
        total_tris += len(ob.data.loop_triangles)

bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f"{NAME}.glb"), export_format='GLB',
                          export_apply=True, export_yup=True)
bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f"{NAME}.fbx"), use_selection=False,
                         apply_unit_scale=True)
print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt,
                               "materials": len(bpy.data.materials),
                               "probe_pass": total_tris >= 600}))
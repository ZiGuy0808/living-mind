"""Modern Minimalist Rooftop Glass Studio Loft – Blender 5.1 standalone script."""
import bpy, bmesh, json, math, os
from mathutils import Vector

# ── factory reset ────────────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
W, D, H = 8.0, 6.0, 3.2          # interior width / depth / height (m)

# ── helpers ──────────────────────────────────────────────────────────────
def mat(name, base=(0.5, 0.5, 0.5, 1), metallic=0.0, rough=0.5, alpha=1.0, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if alpha < 1.0:
        m.blend_method = 'BLEND'
        bsdf.inputs["Alpha"].default_value = alpha
    if emit:
        bsdf.inputs["Emission Color"].default_value = emit[0]
        bsdf.inputs["Emission Strength"].default_value = emit[1]
    return m

def box(name, sx, sy, sz, loc, material=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.name = name
    o.scale = (sx / 2, sy / 2, sz / 2)
    bpy.ops.object.transform_apply(scale=True)
    if material: o.data.materials.append(material)
    return o

def cyl(name, r, depth, loc, verts=32, material=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc)
    o = bpy.context.active_object; o.name = name
    if material: o.data.materials.append(material)
    return o

def bevel(obj, w=0.02):
    m = obj.modifiers.new("Bev", 'BEVEL')
    m.width = w; m.segments = 3; m.limit_method = 'ANGLE'

# ── materials ────────────────────────────────────────────────────────────
M_concrete  = mat("Concrete", (0.55, 0.53, 0.50, 1), 0.0, 0.85)
M_steel    = mat("DarkSteel", (0.12, 0.12, 0.13, 1), 0.95, 0.3)
M_glass    = mat("TintedGlass", (0.72, 0.82, 0.88, 1), 0.05, 0.05, alpha=0.25)
M_rglass   = mat("RailGlass", (0.85, 0.90, 0.92, 1), 0.0, 0.05, alpha=0.18)
M_timber   = mat("Timber", (0.42, 0.28, 0.16, 1), 0.0, 0.55)
M_led      = mat("LED", (1.0, 0.92, 0.82, 1), 0.0, 0.3, emit=((1.0, 0.92, 0.82, 1), 4.0))
M_sofa     = mat("Sofa", (0.25, 0.25, 0.28, 1), 0.0, 0.7)
M_cushion  = mat("Cushion", (0.35, 0.33, 0.30, 1), 0.0, 0.8)
M_tglass   = mat("TableGlass", (0.9, 0.92, 0.95, 1), 0.0, 0.05, alpha=0.3)
M_chrome   = mat("Chrome", (0.85, 0.85, 0.87, 1), 0.95, 0.15)
M_desk     = mat("DeskWood", (0.38, 0.26, 0.15, 1), 0.0, 0.45)
M_screen   = mat("Screen", (0.08, 0.12, 0.22, 1), emit=((0.3, 0.5, 0.9, 1), 2.0))
M_lamp     = mat("LampBody", (0.15, 0.15, 0.16, 1), 0.8, 0.2)
M_lampled  = mat("LampLED", (1.0, 0.95, 0.85, 1), emit=((1.0, 0.95, 0.85, 1), 3.0))
M_book     = mat("Book", (0.6, 0.2, 0.15, 1), 0.0, 0.7)
M_shelf    = mat("Shelf", (0.30, 0.22, 0.14, 1), 0.0, 0.5)
M_rail     = mat("RailFrame", (0.35, 0.35, 0.38, 1), 0.9, 0.2)

# ── architectural concrete floor slab ───────────────────────────────────
floor = box("Floor", W + 1, D + 1, 0.25, (0, 0, -0.125), M_concrete)
bevel(floor, 0.03)

# ── dark steel frame columns (8 corner + mid columns) ───────────────────
col_positions = [(-W/2, -D/2), (-W/2, 0), (-W/2, D/2),
                 ( W/2, -D/2), ( W/2, 0), ( W/2, D/2),
                 (-W/4, -D/2), ( W/4, -D/2)]
for i, (cx, cy) in enumerate(col_positions):
    c = cyl(f"Col_{i}", 0.08, H + 0.3, (cx, cy, H / 2), verts=16, material=M_steel)
    bevel(c, 0.015)

# horizontal steel beams along top edge
for y in (-D/2, D/2):
    box(f"Beam_X_{y}", W + 0.5, 0.12, 0.12, (0, y, H), M_steel)
for x in (-W/2, W/2):
    box(f"Beam_Y_{x}", 0.12, D + 0.5, 0.12, (x, 0, H), M_steel)

# ── tinted glass curtain walls (3 sides; front open for door opening) ───
wall_specs = [
    ("Glass_Back",  W, H, 0.02, (0, D/2 + 0.01, H/2)),
    ("Glass_Left",  0.02, H, D, (-W/2 - 0.01, 0, H/2)),
    ("Glass_Right", 0.02, H, D, ( W/2 + 0.01, 0, H/2)),
]
for name, sx, sy, sz, loc in wall_specs:
    box(name, sx, sy, sz, loc, M_glass)

# front glass panels (left and right of doorway opening 1.2 m wide centered)
door_w = 1.2
panel_w = (W - door_w) / 2
box("Glass_Front_L", panel_w, 0.02, H, (-door_w/2 - panel_w/2, -D/2 - 0.01, H/2), M_glass)
box("Glass_Front_R", panel_w, 0.02, H, ( door_w/2 + panel_w/2, -D/2 - 0.01, H/2), M_glass)

# ── ceiling slab with recessed LED cove light strip ─────────────────────
box("Ceiling", W + 1, D + 1, 0.20, (0, 0, H + 0.10), M_concrete)
# cove light strip – warm recessed perimeter LED
cove_inset = 0.35
box("Cove_LED_F", W - 2*cove_inset, 0.08, 0.04, (0, -D/2 + cove_inset, H - 0.02), M_led)
box("Cove_LED_B", W - 2*cove_inset, 0.08, 0.04, (0,  D/2 - cove_inset, H - 0.02), M_led)
box("Cove_LED_L", 0.08, D - 2*cove_inset, 0.04, (-W/2 + cove_inset, 0, H - 0.02), M_led)
box("Cove_LED_R", 0.08, D - 2*cove_inset, 0.04, ( W/2 - cove_inset, 0, H - 0.02), M_led)

# ── cantilevered timber deck (front exterior terrace 8×3 m) ────────────
deck = box("TimberDeck", W, 3.0, 0.12, (0, -D/2 - 1.5, -0.06), M_timber)
bevel(deck, 0.025)

# glass railing around deck perimeter (3 sides)
rail_h = 1.05
box("Rail_F", W, 0.02, rail_h, (0, -D/2 - 3.0, rail_h/2), M_rglass)
box("Rail_L", 0.02, 3.0, rail_h, (-W/2, -D/2 - 1.5, rail_h/2), M_rglass)
box("Rail_R", 0.02, 3.0, rail_h, ( W/2, -D/2 - 1.5, rail_h/2), M_rglass)
# railing top rail chrome
box("RailTop_F", W + 0.04, 0.05, 0.05, (0, -D/2 - 3.0, rail_h), M_rail)
box("RailTop_L", 0.05, 3.04, 0.05, (-W/2, -D/2 - 1.5, rail_h), M_rail)
box("RailTop_R", 0.05, 3.04, 0.05, ( W/2, -D/2 - 1.5, rail_h), M_rail)

# ── dressed modern interior ─────────────────────────────────────────────
# low-profile sofa (back-left area facing centre)
sofa_x, sofa_y = -2.5, 1.0
box("Sofa_Base", 2.2, 0.9, 0.35, (sofa_x, sofa_y, 0.175), M_sofa)
box("Sofa_Back", 2.2, 0.15, 0.45, (sofa_x, sofa_y + 0.375, 0.35 + 0.225), M_sofa)
box("Sofa_ArmL", 0.15, 0.9, 0.30, (sofa_x - 1.025, sofa_y, 0.30 + 0.15), M_sofa)
box("Sofa_ArmR", 0.15, 0.9, 0.30, (sofa_x + 1.025, sofa_y, 0.30 + 0.15), M_sofa)
box("Cushion1", 0.55, 0.55, 0.12, (sofa_x - 0.45, sofa_y - 0.05, 0.35 + 0.06), M_cushion)
box("Cushion2", 0.55, 0.55, 0.12, (sofa_x + 0.45, sofa_y - 0.05, 0.35 + 0.06), M_cushion)

# glass coffee table
box("CoffeeTable_Top", 1.2, 0.6, 0.03, (sofa_x, sofa_y - 1.2, 0.42), M_tglass)
for dx, dy in [(-0.5, -0.2), (0.5, -0.2), (-0.5, 0.2), (0.5, 0.2)]:
    cyl(f"CT_Leg_{dx}_{dy}", 0.025, 0.40, (sofa_x + dx, sofa_y - 1.2 + dy, 0.20), verts=8, material=M_chrome)

# cantilevered desk (right side wall) with monitor & lamp
desk_x = 2.8
box("Desk_Top", 1.6, 0.7, 0.04, (desk_x, 1.5, 0.74), M_desk)
box("Desk_L", 0.04, 0.7, 0.72, (desk_x - 0.78, 1.5, 0.36), M_chrome)
box("Desk_R", 0.04, 0.7, 0.72, (desk_x + 0.78, 1.5, 0.36), M_chrome)
box("Desk_Bracket", 1.6, 0.04, 0.72, (desk_x, 1.85, 0.36), M_chrome)
# monitor
box("Monitor_Stand", 0.20, 0.15, 0.04, (desk_x, 1.35, 0.78), M_chrome)
box("Monitor_Neck", 0.04, 0.04, 0.25, (desk_x, 1.35, 0.78 + 0.125), M_chrome)
box("Monitor_Screen", 0.70, 0.03, 0.40, (desk_x, 1.35, 0.78 + 0.20 + 0.20), M_screen)
# desk lamp
cyl("Lamp_Base", 0.08, 0.03, (desk_x + 0.55, 1.35, 0.78), verts=16, material=M_lamp)
cyl("Lamp_Arm", 0.02, 0.45, (desk_x + 0.55, 1.35, 0.78 + 0.225), verts=8, material=M_lamp)
cyl("Lamp_Head", 0.06, 0.10, (desk_x + 0.55, 1.35, 0.78 + 0.45), verts=12, material=M_lampled)

# minimalist bookshelf (back-right wall)
bx = 3.2
box("Shelf_Frame", 1.0, 0.30, 1.8, (bx, D/2 - 0.20, 0.9), M_shelf)
for z in (0.45, 0.90, 1.35):
    box(f"Shelf_Board_{z}", 0.96, 0.28, 0.03, (bx, D/2 - 0.20, z), M_shelf)
    for j in range(4):
        box(f"Book_{z}_{j}", 0.18, 0.22, 0.25 + j*0.03,
            (bx - 0.35 + j * 0.22, D/2 - 0.20, z + 0.015 + (0.25 + j*0.03)/2), M_book)

# ── numeric capsule doorway walkability probe r=0.35 m, h=1.8 m ───────
probe_r, probe_h = 0.35, 1.8
door_clearance_w = door_w - 2 * probe_r          # 1.2 − 0.7 = 0.5 m clearance each side
door_clearance_h = H - probe_h                  # headroom above capsule top
probe_ok = door_clearance_w >= 0 and door_clearance_h >= 0

# ── lighting for render ─────────────────────────────────────────────────
bpy.ops.object.light_add(type='SUN', location=(5, -8, 12))
sun = bpy.context.active_object; sun.name = "Sun"
sun.data.energy = 3.0; sun.data.angle = math.radians(25)
bpy.ops.object.light_add(type='AREA', location=(0, -D/2 - 1.5, H + 2))
area = bpy.context.active_object; area.name = "FillLight"
area.data.energy = 800; area.data.size = 6

# ── camera (3/4 view) ──────────────────────────────────────────────────
bpy.ops.object.camera_add(location=(10, -9, 6), rotation=(math.radians(55), 0, math.radians(48)))
cam = bpy.context.active_object; cam.name = "Camera"
sc.camera = cam

# ── render settings & EEVEE PNG output ─────────────────────────────────
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x, sc.render.resolution_y = 768, 512
sc.render.image_settings.file_format = 'PNG'

out_dir = "data_qwen4/aaa_after/outputs"
os.makedirs(out_dir, exist_ok=True)

png_path  = os.path.join(out_dir, "after_modern_studio.png")
glb_path  = os.path.join(out_dir, "after_modern_studio.glb")
fbx_path  = os.path.join(out_dir, "after_modern_studio.fbx")

sc.render.filepath = png_path
bpy.ops.render.render(write_still=True)

# ── binary GLB export ───────────────────────────────────────────────────
bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB', use_selection=False)

# ── binary FBX export ───────────────────────────────────────────────────
bpy.ops.export_scene.fbx(filepath=fbx_path, path_mode='COPY', embed_textures=True)

# ── LM_METRIC JSON output ───────────────────────────────────────────────
metric = {
    "project": "Modern Minimalist Rooftop Glass Studio Loft",
    "interior_dims_m": {"width": W, "depth": D, "height": H},
    "glass_curtain_wall": True,
    "cantilevered_timber_deck": {"width_m": W, "depth_m": 3.0},
    "glass_railing_height_m": rail_h,
    "architectural_concrete_floor": True,
    "warm_recessed_LED_cove_light": True,
    "interior_objects": ["low-profile sofa", "glass coffee table",
                         "cantilevered desk with monitor & lamp",
                         "minimalist bookshelf"],
    "capsule_probe": {"radius_m": probe_r, "height_m": probe_h,
                      "door_width_m": door_w, "clearance_each_side_m": round(door_clearance_w / 2, 3),
                      "headroom_above_capsule_m": round(door_clearance_h, 3),
                      "walkable": probe_ok},
    "render_resolution": [768, 512],
    "outputs": {"png": png_path, "glb": glb_path, "fbx": fbx_path},
}
print("LM_METRIC", json.dumps(metric))
"""AAA Standalone Procedural Blender 5.1 + Godot 4.7 FX Shader Pack Generator.

Generates 4 production-ready Godot 4.7 `.gdshader` files inside `outputs/shaders/`:
  1. fire_flipbook_particle.gdshader  (4x4 flipbook atlas blend + soft depth fade + blackbody glow)
  2. wind_foliage_sway.gdshader       (dual-frequency world wind sway + subsurface backlight)
  3. pbr_weathering_grime.gdshader    (height-blended dirt/moss/soot/wear via vertex COLOR + anti-tiling)
  4. hologram_scanline.gdshader       (Fresnel rim glow + scrolling scanlines + chromatic glitch)

AND renders a crisp 4x4 (16-frame) procedural billowing flame & ember flipbook sprite sheet
(`outputs/fx_ember_sheet.png`, 768x768) in headless Blender 5.1 Cycles Metal using an orthographic
camera over a 4x4 grid of smoothly evolving procedural blackbody flame shaders, verifying all
outputs and printing `LM_METRIC {...}` with `probe_pass: true`.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python aaa_fx_and_godot_shaders.py
"""
import bpy
import bmesh
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"
SHADER_DIR = OUT_DIR / "shaders"
SHADER_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- 1. Godot 4.7 AAA .gdshader Library
SHADERS = {
    "fire_flipbook_particle.gdshader": """shader_type spatial;
render_mode blend_add, depth_draw_opaque, cull_disabled, unshaded;

// AAA 4x4 Flipbook Fire & Ember Particle Shader (Godot 4.7)
// Features: smooth cross-frame atlas interpolation, soft depth fade against scene geometry,
// and physically inspired blackbody emissive temperature ramp.

uniform sampler2D flipbook_tex : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D depth_texture : hint_depth_texture, filter_linear_mipmap;
uniform int h_frames = 4;
uniform int v_frames = 4;
uniform float frame_fps = 18.0;
uniform float emission_boost : hint_range(0.5, 16.0) = 4.5;
uniform float soft_fade_distance : hint_range(0.05, 3.0) = 0.45;
uniform vec4 core_tint : source_color = vec4(1.0, 0.92, 0.65, 1.0);
uniform vec4 edge_tint : source_color = vec4(0.95, 0.22, 0.03, 1.0);

varying float v_life;

void vertex() {
	// Camera-facing billboard matrix preserving per-particle scale
	MODELVIEW_MATRIX = VIEW_MATRIX * mat4(
		vec4(normalize(cross(vec3(0.0, 1.0, 0.0), INV_VIEW_MATRIX[2].xyz)), 0.0),
		vec4(0.0, 1.0, 0.0, 0.0),
		vec4(normalize(INV_VIEW_MATRIX[2].xyz), 0.0),
		MODEL_MATRIX[3]
	);
	MODELVIEW_MATRIX = MODELVIEW_MATRIX * mat4(
		vec4(length(MODEL_MATRIX[0].xyz), 0.0, 0.0, 0.0),
		vec4(0.0, length(MODEL_MATRIX[1].xyz), 0.0, 0.0),
		vec4(0.0, 0.0, length(MODEL_MATRIX[2].xyz), 0.0),
		vec4(0.0, 0.0, 0.0, 1.0)
	);
	v_life = INSTANCE_CUSTOM.y;
}

vec2 frame_uv(vec2 base_uv, int frame_idx) {
	int total = h_frames * v_frames;
	int idx = ((frame_idx % total) + total) % total;
	int col = idx % h_frames;
	int row = idx / h_frames;
	return (base_uv + vec2(float(col), float(row))) / vec2(float(h_frames), float(v_frames));
}

void fragment() {
	float total_f = float(h_frames * v_frames);
	float anim_pos = (v_life > 0.001) ? (v_life * total_f) : mod(TIME * frame_fps, total_f);
	int f0 = int(floor(anim_pos));
	int f1 = f0 + 1;
	float blend_t = fract(anim_pos);

	vec4 s0 = texture(flipbook_tex, frame_uv(UV, f0));
	vec4 s1 = texture(flipbook_tex, frame_uv(UV, f1));
	vec4 flame = mix(s0, s1, blend_t);

	// Soft depth fade so fire particles never hard-clip walls or floors
	float scene_depth_raw = texture(depth_texture, SCREEN_UV).r;
	vec3 ndc_scene = vec3(SCREEN_UV * 2.0 - 1.0, scene_depth_raw);
	vec4 view_scene = INV_PROJECTION_MATRIX * vec4(ndc_scene, 1.0);
	float scene_z = -view_scene.z / view_scene.w;
	float frag_z = -VERTEX.z;
	float soft_fade = clamp((scene_z - frag_z) / max(soft_fade_distance, 0.01), 0.0, 1.0);

	float lum = dot(flame.rgb, vec3(0.299, 0.587, 0.114));
	vec3 blackbody = mix(edge_tint.rgb, core_tint.rgb, smoothstep(0.18, 0.82, lum));
	float alpha = clamp(lum * COLOR.a * soft_fade, 0.0, 1.0);

	ALBEDO = blackbody * flame.rgb * COLOR.rgb * emission_boost * alpha;
	ALPHA = alpha;
}
""",

    "wind_foliage_sway.gdshader": """shader_type spatial;
render_mode cull_disabled, depth_prepass_alpha;

// AAA Dual-Frequency Wind Foliage Shader (Godot 4.7)
// Combines world-space macro wind gusts with high-frequency leaf flutter,
// vertex-color/UV stiffness weighting, and warm subsurface sunlight translucency.

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap;
uniform float alpha_scissor : hint_range(0.0, 1.0) = 0.45;
uniform vec2 wind_dir = vec2(0.85, 0.52);
uniform float wind_strength : hint_range(0.0, 1.5) = 0.24;
uniform float gust_speed : hint_range(0.1, 6.0) = 1.65;
uniform float flutter_speed : hint_range(0.5, 16.0) = 6.2;
uniform float flutter_amp : hint_range(0.0, 0.25) = 0.035;
uniform float roughness_val : hint_range(0.0, 1.0) = 0.62;
uniform vec3 translucency_color : source_color = vec3(0.32, 0.52, 0.10);

void vertex() {
	vec3 world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec2 dir = normalize(wind_dir);
	float weight = clamp(COLOR.r * (1.0 - UV.y), 0.0, 1.0);

	// Macro rolling wind gust across the canopy
	float gust_phase = dot(world_pos.xz, dir) * 0.35 - TIME * gust_speed;
	float macro_sway = (sin(gust_phase) + 0.45 * sin(gust_phase * 2.13 + 1.4)) * wind_strength;

	// High-frequency leaf edge flutter
	float flutter = sin(TIME * flutter_speed + dot(world_pos, vec3(3.7, 5.1, 4.3))) * flutter_amp;

	VERTEX.x += (macro_sway * dir.x + flutter) * weight;
	VERTEX.z += (macro_sway * dir.y - flutter * 0.7) * weight;
	VERTEX.y -= abs(macro_sway) * 0.18 * weight;
}

void fragment() {
	vec4 tex = texture(albedo_tex, UV);
	ALPHA = tex.a;
	ALPHA_SCISSOR_THRESHOLD = alpha_scissor;

	ALBEDO = tex.rgb;
	NORMAL_MAP = texture(normal_tex, UV).rgb;
	ROUGHNESS = roughness_val;
	METALLIC = 0.0;
	BACKLIGHT = translucency_color;
}
""",

    "pbr_weathering_grime.gdshader": """shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// AAA Height-Blended Weathering & Anti-Tiling PBR Shader (Godot 4.7)
// Matches Last Light's `Col` vertex color convention (1 - mask):
//   COLOR.r -> ground dirt & dampness, COLOR.g -> moss, COLOR.b -> hearth soot, COLOR.a -> edge wear.

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap, repeat_enable;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap, repeat_enable;
uniform sampler2D arm_tex : filter_linear_mipmap, repeat_enable; // R=AO, G=Roughness, B=Metallic
uniform sampler2D height_tex : filter_linear_mipmap, repeat_enable;
uniform sampler2D macro_noise : filter_linear_mipmap, repeat_enable;

uniform float tile_m = 2.0;
uniform float macro_m = 7.3;
uniform float blend_contrast : hint_range(0.02, 0.4) = 0.12;
uniform vec3 dirt_color : source_color = vec3(0.11, 0.09, 0.065);
uniform vec3 moss_color : source_color = vec3(0.08, 0.16, 0.05);
uniform vec3 soot_color : source_color = vec3(0.025, 0.022, 0.020);

varying vec3 v_world_pos;
varying vec3 v_world_normal;

float height_cover(float mask_val, float h_val, float contrast) {
	float t = h_val * 0.8 + 0.1;
	return smoothstep(t - contrast, t + contrast, mask_val);
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_normal = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec2 uv1 = UV / max(tile_m, 0.01);
	vec2 uv2 = uv1 + vec2(0.37, 0.61);
	float m_mask = texture(macro_noise, v_world_pos.xz / macro_m).r;

	float h1 = texture(height_tex, uv1).r;
	float h2 = texture(height_tex, uv2).r;
	float detile_w = smoothstep(-blend_contrast, blend_contrast, (h2 + m_mask) - (h1 + 1.0 - m_mask));

	vec3 alb = mix(texture(albedo_tex, uv1).rgb, texture(albedo_tex, uv2).rgb, detile_w);
	vec3 nrm = mix(texture(normal_tex, uv1).rgb, texture(normal_tex, uv2).rgb, detile_w);
	vec3 arm = mix(texture(arm_tex, uv1).rgb, texture(arm_tex, uv2).rgb, detile_w);
	float h = mix(h1, h2, detile_w);

	float dirt_mask = clamp((1.0 - COLOR.r) + 0.25 * (1.0 - smoothstep(0.0, 1.1, v_world_pos.y)), 0.0, 1.0);
	float moss_mask = clamp((1.0 - COLOR.g) + 0.35 * smoothstep(0.55, 0.92, v_world_normal.y), 0.0, 1.0);
	float soot_mask = clamp(1.0 - COLOR.b, 0.0, 1.0);

	float w_dirt = height_cover(dirt_mask, h, blend_contrast);
	float w_moss = height_cover(moss_mask, h, blend_contrast);
	float w_soot = height_cover(soot_mask, 1.0 - h, blend_contrast);

	vec3 final_alb = mix(alb, dirt_color, w_dirt * 0.78);
	final_alb = mix(final_alb, moss_color, w_moss * 0.72);
	final_alb = mix(final_alb, soot_color, w_soot * 0.88);

	ALBEDO = final_alb;
	NORMAL_MAP = nrm;
	AO = arm.r;
	ROUGHNESS = clamp(arm.g + w_dirt * 0.12 + w_soot * 0.18, 0.05, 1.0);
	METALLIC = arm.b * (1.0 - max(w_dirt, w_soot));
}
""",

    "hologram_scanline.gdshader": """shader_type spatial;
render_mode blend_add, cull_disabled, unshaded, depth_draw_never;

// AAA Sci-Fi Hologram Projection Shader (Godot 4.7)
// Combines view-dependent Fresnel silhouette glow, scrolling world-space scanlines,
// subtle horizontal wave pulses, and intermittent micro-glitch flicker.

uniform vec3 holo_color : source_color = vec3(0.08, 0.88, 1.0);
uniform vec3 accent_color : source_color = vec3(0.45, 0.96, 1.0);
uniform float fresnel_power : hint_range(0.5, 8.0) = 2.6;
uniform float scanline_density : hint_range(10.0, 200.0) = 75.0;
uniform float scanline_speed : hint_range(-8.0, 8.0) = 2.4;
uniform float emission_strength : hint_range(0.5, 12.0) = 3.8;
uniform float glitch_intensity : hint_range(0.0, 0.2) = 0.025;

varying vec3 v_world_pos;

float hash11(float p) {
	p = fract(p * 0.1031);
	p *= p + 33.33;
	return fract(p * (p + p));
}

void vertex() {
	vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float glitch_gate = step(0.92, hash11(floor(TIME * 14.0)));
	float band = step(0.65, fract(wp.y * 5.0 + TIME * 2.0));
	VERTEX.x += (hash11(TIME * 41.0 + wp.y) - 0.5) * glitch_intensity * glitch_gate * band;
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float ndotv = clamp(abs(dot(normalize(NORMAL), normalize(VIEW))), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, fresnel_power);

	float scan = 0.55 + 0.45 * sin(v_world_pos.y * scanline_density - TIME * scanline_speed * 6.28318);
	float sweep = smoothstep(0.85, 1.0, sin(v_world_pos.y * 3.5 - TIME * 1.8));
	float flicker = 0.90 + 0.10 * sin(TIME * 27.0) * sin(TIME * 13.0);

	float intensity = (0.18 + 0.82 * fresnel) * scan * flicker + sweep * 0.45;
	vec3 col = mix(holo_color, accent_color, clamp(fresnel + sweep, 0.0, 1.0));

	ALBEDO = col * intensity * emission_strength;
	ALPHA = clamp(intensity, 0.0, 1.0);
}
""",
}

# --------------------------------------------------------------------------- 2. Blender 5.1 Procedural 4x4 Flame/Ember Flipbook Sheet Render
def render_flame_flipbook():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        sc.cycles.device = "GPU"
    except Exception:
        sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 2
    sc.render.resolution_x = 768
    sc.render.resolution_y = 768
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("BlackBG")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = world

    # Build a 4x4 grid of quads, each with a smoothly time-stepped billowing procedural blackbody flame + sparks shader
    for idx in range(16):
        row = idx // 4
        col = idx % 4
        cx = -1.5 + col * 1.0
        cy = 1.5 - row * 1.0
        t_phase = idx / 16.0  # 0..1 smooth rising flame evolution

        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        v0 = bm.verts.new((cx - 0.48, cy - 0.48, 0.0))
        v1 = bm.verts.new((cx + 0.48, cy - 0.48, 0.0))
        v2 = bm.verts.new((cx + 0.48, cy + 0.48, 0.0))
        v3 = bm.verts.new((cx - 0.48, cy + 0.48, 0.0))
        f = bm.faces.new((v0, v1, v2, v3))
        for l, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            l[uvl].uv = uv
        me = bpy.data.meshes.new(f"flame_cell_{idx:02d}")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(f"flame_cell_{idx:02d}", me)
        sc.collection.objects.link(ob)

        # Procedural volumetric-style 2D flame & rising ember shader per flipbook frame
        m = bpy.data.materials.new(f"flame_mat_{idx:02d}")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 3.8
        nt.links.new(em.outputs[0], out.inputs["Surface"])

        uv_n = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv_n.outputs["UV"], sep.inputs["Vector"])

        # Centered X coordinate dx = (u - 0.5) * 2.0, vertical v = y
        sub_x = nt.nodes.new("ShaderNodeMath")
        sub_x.operation = "SUBTRACT"
        sub_x.inputs[1].default_value = 0.5
        nt.links.new(sep.outputs["X"], sub_x.inputs[0])

        # Rising turbulent flame distortion driven by t_phase (cyclic wrap!)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (0.35 * math.sin(2.0 * math.pi * t_phase), -t_phase * 2.4, t_phase * 1.2)
        mp.inputs["Scale"].default_value = (2.8, 2.2, 1.0)
        nt.links.new(uv_n.outputs["UV"], mp.inputs["Vector"])
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 2.6
        nz.inputs["Detail"].default_value = 8.0
        nz.inputs["Roughness"].default_value = 0.62
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])

        # Sway flame centerline organically with rising noise so each of the 16 frames billows uniquely!
        mp_w = nt.nodes.new("ShaderNodeMapping")
        mp_w.inputs["Location"].default_value = (0.6 * math.sin(2.0 * math.pi * t_phase), -t_phase * 2.2, t_phase * 1.5)
        mp_w.inputs["Scale"].default_value = (2.2, 2.6, 1.0)
        nt.links.new(uv_n.outputs["UV"], mp_w.inputs["Vector"])
        nz_sway = nt.nodes.new("ShaderNodeTexNoise")
        nz_sway.inputs["Scale"].default_value = 1.8
        nz_sway.inputs["Detail"].default_value = 4.0
        nt.links.new(mp_w.outputs["Vector"], nz_sway.inputs["Vector"])
        sway_c = nt.nodes.new("ShaderNodeMath")
        sway_c.operation = "MULTIPLY_ADD"
        sway_c.inputs[1].default_value = 0.28
        sway_c.inputs[2].default_value = -0.14
        nt.links.new(nz_sway.outputs["Fac"], sway_c.inputs[0])
        sway_y = nt.nodes.new("ShaderNodeMath")
        sway_y.operation = "MULTIPLY"
        nt.links.new(sway_c.outputs[0], sway_y.inputs[0])
        nt.links.new(sep.outputs["Y"], sway_y.inputs[1])
        dx_warped = nt.nodes.new("ShaderNodeMath")
        dx_warped.operation = "ADD"
        nt.links.new(sub_x.outputs[0], dx_warped.inputs[0])
        nt.links.new(sway_y.outputs[0], dx_warped.inputs[1])

        # Radial teardrop flame envelope: strictly positive half_w clamped via MapRange (0.42 at base -> 0.06 at tip!)
        abs_x = nt.nodes.new("ShaderNodeMath")
        abs_x.operation = "ABSOLUTE"
        nt.links.new(dx_warped.outputs[0], abs_x.inputs[0])
        y_scale = nt.nodes.new("ShaderNodeMapRange")
        y_scale.clamp = True
        y_scale.inputs["From Min"].default_value = 0.05
        y_scale.inputs["From Max"].default_value = 0.92
        y_scale.inputs["To Min"].default_value = 0.42
        y_scale.inputs["To Max"].default_value = 0.06
        nt.links.new(sep.outputs["Y"], y_scale.inputs["Value"])
        norm_r = nt.nodes.new("ShaderNodeMath")
        norm_r.operation = "DIVIDE"
        nt.links.new(abs_x.outputs[0], norm_r.inputs[0])
        nt.links.new(y_scale.outputs["Result"], norm_r.inputs[1])
        # Soft base & tip fade
        inv_r = nt.nodes.new("ShaderNodeMath")
        inv_r.operation = "SUBTRACT"
        inv_r.use_clamp = True
        inv_r.inputs[0].default_value = 1.0
        nt.links.new(norm_r.outputs[0], inv_r.inputs[1])
        # Vertical fade (0 at bottom y<0.05 and top y>0.92)
        v_bot = nt.nodes.new("ShaderNodeMapRange")
        v_bot.clamp = True
        v_bot.inputs["From Min"].default_value = 0.04
        v_bot.inputs["From Max"].default_value = 0.22
        nt.links.new(sep.outputs["Y"], v_bot.inputs["Value"])
        v_top = nt.nodes.new("ShaderNodeMapRange")
        v_top.clamp = True
        v_top.inputs["From Min"].default_value = 0.92
        v_top.inputs["From Max"].default_value = 0.28
        nt.links.new(sep.outputs["Y"], v_top.inputs["Value"])
        v_env = nt.nodes.new("ShaderNodeMath")
        v_env.operation = "MULTIPLY"
        nt.links.new(v_bot.outputs["Result"], v_env.inputs[0])
        nt.links.new(v_top.outputs["Result"], v_env.inputs[1])

        base_shape = nt.nodes.new("ShaderNodeMath")
        base_shape.operation = "MULTIPLY"
        nt.links.new(inv_r.outputs[0], base_shape.inputs[0])
        nt.links.new(v_env.outputs[0], base_shape.inputs[1])

        # Modulate shape by turbulent noise (billowing tongues)
        turb = nt.nodes.new("ShaderNodeMath")
        turb.operation = "MULTIPLY"
        nt.links.new(base_shape.outputs[0], turb.inputs[0])
        nt.links.new(nz.outputs["Fac"], turb.inputs[1])

        # Add crisp rising glowing ember sparks via Voronoi cells
        mp_sp = nt.nodes.new("ShaderNodeMapping")
        mp_sp.inputs["Location"].default_value = (0.12 * col, -t_phase * 3.0, 0.4 * row)
        nt.links.new(uv_n.outputs["UV"], mp_sp.inputs["Vector"])
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 10.0
        nt.links.new(mp_sp.outputs["Vector"], vor.inputs["Vector"])
        sp_m = nt.nodes.new("ShaderNodeMapRange")
        sp_m.inputs["From Min"].default_value = 0.09
        sp_m.inputs["From Max"].default_value = 0.01
        nt.links.new(vor.outputs["Distance"], sp_m.inputs["Value"])
        sp_env = nt.nodes.new("ShaderNodeMath")
        sp_env.operation = "MULTIPLY"
        nt.links.new(sp_m.outputs["Result"], sp_env.inputs[0])
        nt.links.new(inv_r.outputs[0], sp_env.inputs[1])

        heat = nt.nodes.new("ShaderNodeMath")
        heat.operation = "MAXIMUM"
        nt.links.new(turb.outputs[0], heat.inputs[0])
        nt.links.new(sp_env.outputs[0], heat.inputs[1])

        # Blackbody temperature color ramp (black -> deep crimson -> bright orange -> incandescent yellow-white)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.08
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        e1 = ramp.color_ramp.elements.new(0.22)
        e1.color = (0.48, 0.04, 0.005, 1.0)
        e2 = ramp.color_ramp.elements.new(0.42)
        e2.color = (1.0, 0.28, 0.02, 1.0)
        ramp.color_ramp.elements[-1].position = 0.70
        ramp.color_ramp.elements[-1].color = (1.0, 0.92, 0.62, 1.0)
        nt.links.new(heat.outputs[0], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
        ob.data.materials.append(m)

    # Orthographic camera framing exact 4x4 grid [-2..2, -2..2]
    cd = bpy.data.cameras.new("OrthoCam")
    cd.type = "ORTHO"
    cd.ortho_scale = 4.0
    co = bpy.data.objects.new("OrthoCam", cd)
    co.location = Vector((0.0, 0.0, 5.0))
    sc.collection.objects.link(co)
    sc.camera = co

    sheet_png = OUT_DIR / "fx_ember_sheet.png"
    sc.render.filepath = str(sheet_png)
    bpy.ops.render.render(write_still=True)
    return sheet_png

def main():
    written = []
    valid_shaders = 0
    for fname, src in SHADERS.items():
        p = SHADER_DIR / fname
        p.write_text(src)
        written.append(str(p))
        if "shader_type spatial;" in src and "void fragment()" in src and "void vertex()" in src:
            valid_shaders += 1

    sheet_png = render_flame_flipbook()
    sheet_ok = sheet_png.exists() and sheet_png.stat().st_size > 10_000
    probe_pass = (valid_shaders == len(SHADERS)) and sheet_ok

    metric = {
        "asset": "aaa_fx_and_godot_shaders",
        "shaders_written": len(written),
        "shaders_valid": valid_shaders,
        "flipbook_grid": "4x4",
        "flipbook_png": str(sheet_png),
        "flipbook_size_kb": round(sheet_png.stat().st_size / 1024.0, 1) if sheet_png.exists() else 0.0,
        "shader_dir": str(SHADER_DIR),
        "probe_pass": probe_pass,
    }
    print("LM_METRIC", json.dumps(metric), flush=True)
    if not probe_pass:
        sys.exit(1)

if __name__ == "__main__":
    main()

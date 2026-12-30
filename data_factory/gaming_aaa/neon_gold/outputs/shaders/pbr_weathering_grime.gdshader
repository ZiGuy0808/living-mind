shader_type spatial;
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

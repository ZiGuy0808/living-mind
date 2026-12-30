shader_type spatial;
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

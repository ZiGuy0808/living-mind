shader_type spatial;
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

shader_type spatial;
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

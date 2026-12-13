#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "common.glsl"

layout(set = 0, binding = 0) uniform texture2D textures[];
// [min * 2 + mag], 0 nearest, 1 linear
layout(set = 0, binding = 1) uniform sampler samplers[4];

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_pos;
layout(location = 2) flat in uint v_instance;

layout(location = 0) out vec4 out_color;

float rounded_coverage(vec2 p, vec4 clip, vec4 radii) {
    vec2 half_size = clip.zw * 0.5;
    vec2 q = p - (clip.xy + half_size);
    float r = q.x < 0.0 ? (q.y < 0.0 ? radii.x : radii.w) : (q.y < 0.0 ? radii.y : radii.z);
    vec2 d = abs(q) - half_size + r;
    float dist = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
    return clamp(0.5 - dist, 0.0, 1.0);
}

void main() {
    Instance quad = pc.instances.quads[v_instance];
    vec4 color;
    if ((quad.flags & QUAD_TEXTURE) != 0u) {
        uint slot = quad.texture & 0xffffffu;
        uint sampler_index = quad.texture >> 24;
        color = texture(nonuniformEXT(sampler2D(textures[slot], samplers[sampler_index])), v_uv);
        color = color_convert(pc.colors, color, pc.colors.slot_colors[slot], pc.target) * quad.alpha;
        if ((quad.flags & QUAD_TINT) != 0u) {
            color = color * (1.0 - quad.color.a) + quad.color;
        }
    } else {
        color = quad.color;
    }
    if ((quad.flags & QUAD_CLIP) != 0u) {
        color *= rounded_coverage(v_pos, quad.clip, quad.radii);
    }
    out_color = color;
}

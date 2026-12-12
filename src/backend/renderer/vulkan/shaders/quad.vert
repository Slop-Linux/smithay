#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_pos;
layout(location = 2) flat out uint v_instance;

void main() {
    Instance quad = pc.instances.quads[gl_InstanceIndex];
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec3 position = vec3(quad.rect.xy + corner * quad.rect.zw, 1.0);
    v_uv = vec2(dot(quad.uv_x.xyz, position), dot(quad.uv_y.xyz, position));
    v_pos = position.xy;
    v_instance = gl_InstanceIndex;
    gl_Position = vec4(dot(pc.proj_x.xyz, position), dot(pc.proj_y.xyz, position), 0.0, 1.0);
}

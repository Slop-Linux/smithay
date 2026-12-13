// Shared interface of the quad shaders.
//
// One instanced draw renders a run of quads; every quad reads its parameters from the instance
// buffer through a buffer device address in the push constants. Textures are sampled from one
// bindless array.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

// Instance.flags
const uint QUAD_TEXTURE = 1u;
const uint QUAD_TINT = 2u;
const uint QUAD_CLIP = 4u;

struct Instance {
    // Quad in drawing space (x, y, w, h), already clamped to damage.
    vec4 rect;
    // uv = (dot(uv_x.xyz, p), dot(uv_y.xyz, p)) for drawing-space p = (x, y, 1).
    vec4 uv_x;
    vec4 uv_y;
    // Solid color, or tint for textures; premultiplied.
    vec4 color;
    // Rounded clip rectangle in drawing space (x, y, w, h) and corner radii (tl, tr, br, bl).
    vec4 clip;
    vec4 radii;
    // Bindless slot in the low 24 bits, sampler index in the high 8.
    uint texture;
    uint flags;
    float alpha;
    float _pad;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer Instances {
    Instance quads[];
};

#include "color.glsl"

layout(push_constant, scalar) uniform PushConstants {
    // Drawing space → clip space.
    vec4 proj_x;
    vec4 proj_y;
    Instances instances;
    Colors colors;
    // Colour id of the image drawn into.
    uint target;
} pc;

// Colour conversion between descriptions, see backend/renderer/colorimetry.rs: decode to linear
// light relative to the reference white, change primaries, compress above the target's peak,
// encode. Shared with compositors' own shaders.

// Must match `ColorTransform` in colorimetry.rs.
struct ColorTransform {
    // Rows of the RGB matrix in xyz; w: input scale, output scale, output peak.
    vec4 r0;
    vec4 r1;
    vec4 r2;
    uint input_tf;
    uint output_tf;
    uint flags;
    uint _pad;
};

// Must match MAX_COLORS in vulkan/mod.rs.
const uint MAX_COLORS = 64u;
const uint TRANSFORM_IDENTITY = 1u;
const uint TRANSFORM_TONEMAP = 2u;

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer Colors {
    ColorTransform transforms[MAX_COLORS * MAX_COLORS];
    // Colour id of every bindless slot.
    uint slot_colors[];
};

const float PQ_M1 = 0.1593017578125;
const float PQ_M2 = 78.84375;
const float PQ_C1 = 0.8359375;
const float PQ_C2 = 18.8515625;
const float PQ_C3 = 18.6875;

// Transfer functions, extended to negative values (the ids of `TransferFunction`).
vec3 tf_decode(vec3 e, uint tf) {
    vec3 s = sign(e);
    e = abs(e);
    vec3 v;
    if (tf == 0u) {
        v = mix(pow((e + 0.055) / 1.055, vec3(2.4)), e / 12.92, lessThanEqual(e, vec3(0.04045)));
    } else if (tf == 1u) {
        v = pow(e, vec3(2.2));
    } else if (tf == 2u) {
        v = pow(e, vec3(2.4));
    } else if (tf == 3u || tf == 5u) {
        v = e;
    } else {
        vec3 p = pow(e, vec3(1.0 / PQ_M2));
        v = pow(max(p - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * p), vec3(1.0 / PQ_M1));
    }
    return s * v;
}

vec3 tf_encode(vec3 l, uint tf) {
    vec3 s = sign(l);
    l = abs(l);
    vec3 v;
    if (tf == 0u) {
        v = mix(1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, l * 12.92, lessThanEqual(l, vec3(0.0031308)));
    } else if (tf == 1u) {
        v = pow(l, vec3(1.0 / 2.2));
    } else if (tf == 2u) {
        v = pow(l, vec3(1.0 / 2.4));
    } else if (tf == 3u || tf == 5u) {
        v = l;
    } else {
        vec3 p = pow(l, vec3(PQ_M1));
        v = pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), vec3(PQ_M2));
    }
    return s * v;
}

// Premultiplied `c` from colour id `src` to colour id `dst`.
vec4 color_convert(Colors colors, vec4 c, uint src, uint dst) {
    uint index = src * MAX_COLORS + dst;
    uint flags = colors.transforms[index].flags;
    if ((flags & TRANSFORM_IDENTITY) != 0u) {
        return c;
    }
    ColorTransform t = colors.transforms[index];
    vec3 rgb = c.a > 0.0 ? c.rgb / c.a : c.rgb;
    vec3 lin = tf_decode(rgb, t.input_tf) * t.r0.w;
    vec3 out_rgb = vec3(dot(t.r0.xyz, lin), dot(t.r1.xyz, lin), dot(t.r2.xyz, lin));
    if ((flags & TRANSFORM_TONEMAP) != 0u) {
        float peak = t.r2.w;
        float knee = 0.8 * peak;
        float m = max(out_rgb.r, max(out_rgb.g, out_rgb.b));
        if (m > knee) {
            float x = (m - knee) / (peak - knee);
            out_rgb *= (knee + (peak - knee) * x / (1.0 + x)) / m;
        }
    }
    rgb = tf_encode(out_rgb * t.r1.w, t.output_tf);
    return c.a > 0.0 ? vec4(rgb * c.a, c.a) : vec4(rgb, c.a);
}

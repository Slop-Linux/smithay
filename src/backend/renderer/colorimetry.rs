//! Colour descriptions of buffers and outputs, and the transform between two of them.
//!
//! A description is a set of primaries, a transfer function and the luminances of its encoding.
//! Renderers convert every texture from its description to the one of the target it draws into:
//! values are decoded to linear light relative to the reference white, moved to the target's
//! primaries, compressed above the target's peak, and encoded with the target's transfer function.
//! Compositing (blending) happens in the target's encoding.

/// CIE 1931 xy chromaticities of the red, green and blue primaries and the white point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Primaries {
    /// Red primary.
    pub red: [f32; 2],
    /// Green primary.
    pub green: [f32; 2],
    /// Blue primary.
    pub blue: [f32; 2],
    /// White point.
    pub white: [f32; 2],
}

const D65: [f32; 2] = [0.3127, 0.3290];

impl Primaries {
    /// BT.709 / sRGB.
    pub const SRGB: Self = Self {
        red: [0.64, 0.33],
        green: [0.30, 0.60],
        blue: [0.15, 0.06],
        white: D65,
    };
    /// DCI-P3 primaries with the D65 white point (Display P3).
    pub const DISPLAY_P3: Self = Self {
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
        white: D65,
    };
    /// BT.2020 / BT.2100.
    pub const BT2020: Self = Self {
        red: [0.708, 0.292],
        green: [0.170, 0.797],
        blue: [0.131, 0.046],
        white: D65,
    };

    /// RGB → CIE XYZ (Y = 1 for white).
    fn to_xyz(&self) -> [[f64; 3]; 3] {
        let xyz = |c: [f32; 2]| {
            let (x, y) = (c[0] as f64, c[1] as f64);
            [x / y, 1.0, (1.0 - x - y) / y]
        };
        let (r, g, b, w) = (xyz(self.red), xyz(self.green), xyz(self.blue), xyz(self.white));
        let m = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        let s = mul_vec(&invert(&m), w);
        [
            [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
            [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
            [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
        ]
    }
}

/// Transfer functions the shaders implement. The discriminant is the shader's id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TransferFunction {
    /// IEC 61966-2-1 piecewise sRGB, extended to negative values and values above one.
    Srgb = 0,
    /// Pure power 2.2.
    Gamma22 = 1,
    /// BT.1886 with a zero black level: pure power 2.4.
    Bt1886 = 2,
    /// Linear, extended.
    Linear = 3,
    /// SMPTE ST 2084 (PQ); encoded 1.0 is 10000 cd/m².
    St2084Pq = 4,
    /// Linear, extended, with encoded 1.0 the reference white and `max` the brightest content:
    /// the half-float framebuffer of an HDR mode as CoreAnimation composes it, which the
    /// display pipe places by its EDR factor.
    Edr = 5,
}

/// Luminances of an encoding, in cd/m².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Luminances {
    /// Encoded black.
    pub min: f32,
    /// Encoded 1.0, or for PQ the brightest content (mastering peak).
    pub max: f32,
    /// Diffuse white: what SDR white maps to.
    pub reference: f32,
}

/// How the values of a buffer or an output map to colours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorDescription {
    /// Primaries and white point.
    pub primaries: Primaries,
    /// Transfer function.
    pub transfer: TransferFunction,
    /// Luminances.
    pub luminances: Luminances,
}

impl ColorDescription {
    /// sRGB, what an undescribed buffer is.
    pub const SRGB: Self = Self {
        primaries: Primaries::SRGB,
        transfer: TransferFunction::Srgb,
        luminances: Luminances {
            min: 0.2,
            max: 80.0,
            reference: 80.0,
        },
    };
    /// Display P3: P3-D65 primaries with the sRGB transfer function, as macOS encodes the
    /// framebuffer of Apple's wide-gamut panels.
    pub const DISPLAY_P3: Self = Self {
        primaries: Primaries::DISPLAY_P3,
        ..Self::SRGB
    };
    /// BT.2100 PQ with the BT.2408 reference white.
    pub const BT2100_PQ: Self = Self {
        primaries: Primaries::BT2020,
        transfer: TransferFunction::St2084Pq,
        luminances: Luminances {
            min: 0.005,
            max: 10000.0,
            reference: 203.0,
        },
    };

    /// Linear light of encoded 1.0, relative to the reference white.
    fn scale(&self) -> f32 {
        match self.transfer {
            TransferFunction::St2084Pq => 10000.0 / self.luminances.reference,
            TransferFunction::Edr => 1.0,
            _ => self.luminances.max / self.luminances.reference,
        }
    }

    /// Brightest representable or mastered light, relative to the reference white.
    fn peak(&self) -> f32 {
        self.luminances.max / self.luminances.reference
    }
}

/// The transform from one description to another, in the layout the shaders read
/// (`ColorTransform` in the GLSL, 64 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct ColorTransform {
    /// Rows of the linear RGB → RGB matrix in xyz; w of the rows: input scale (decoded → relative),
    /// output scale (relative → linear encoding), output peak (relative).
    pub rows: [[f32; 4]; 3],
    /// Input transfer function.
    pub input: u32,
    /// Output transfer function.
    pub output: u32,
    /// 1 when the transform is the identity, 2 when the input can exceed the output peak.
    pub flags: u32,
    _pad: u32,
}

/// `ColorTransform::flags`: nothing to do.
pub const TRANSFORM_IDENTITY: u32 = 1;
/// `ColorTransform::flags`: compress highlights above the output peak.
pub const TRANSFORM_TONEMAP: u32 = 2;

impl ColorTransform {
    /// The transform from `src` to `dst`.
    pub fn new(src: &ColorDescription, dst: &ColorDescription) -> Self {
        if src == dst {
            return Self {
                flags: TRANSFORM_IDENTITY,
                ..Default::default()
            };
        }
        let mut m = mul(&invert(&dst.primaries.to_xyz()), &adapt(src.primaries.white, dst.primaries.white));
        m = mul(&m, &src.primaries.to_xyz());
        let out_scale = 1.0 / dst.scale();
        let flags = if src.peak() > dst.peak() * 1.001 { TRANSFORM_TONEMAP } else { 0 };
        let row = |i: usize, w: f32| [m[i][0] as f32, m[i][1] as f32, m[i][2] as f32, w];
        Self {
            rows: [row(0, src.scale()), row(1, out_scale), row(2, dst.peak())],
            input: src.transfer as u32,
            output: dst.transfer as u32,
            flags,
            _pad: 0,
        }
    }

    /// Converts a premultiplied colour, as the shaders do.
    pub fn apply(&self, color: [f32; 4]) -> [f32; 4] {
        if self.flags & TRANSFORM_IDENTITY != 0 {
            return color;
        }
        let a = color[3];
        let unpremultiply = if a > 0.0 { 1.0 / a } else { 1.0 };
        let lin: [f32; 3] =
            std::array::from_fn(|i| decode(color[i] * unpremultiply, self.input) * self.rows[0][3]);
        let mut out: [f32; 3] =
            std::array::from_fn(|i| self.rows[i][0] * lin[0] + self.rows[i][1] * lin[1] + self.rows[i][2] * lin[2]);
        if self.flags & TRANSFORM_TONEMAP != 0 {
            let peak = self.rows[2][3];
            let max = out[0].max(out[1]).max(out[2]);
            let mapped = tonemap(max, peak);
            if max > 0.0 {
                out = out.map(|c| c * mapped / max);
            }
        }
        let alpha = if a > 0.0 { a } else { 1.0 };
        [
            encode(out[0] * self.rows[1][3], self.output) * alpha,
            encode(out[1] * self.rows[1][3], self.output) * alpha,
            encode(out[2] * self.rows[1][3], self.output) * alpha,
            a,
        ]
    }
}

/// Compresses relative light above 80% of `peak` so that it approaches `peak` (Reinhard shoulder).
fn tonemap(value: f32, peak: f32) -> f32 {
    let knee = 0.8 * peak;
    if value <= knee {
        return value;
    }
    let t = (value - knee) / (peak - knee);
    knee + (peak - knee) * t / (1.0 + t)
}

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn decode(e: f32, tf: u32) -> f32 {
    let (s, e) = (e.signum(), e.abs());
    let v = match tf {
        0 => {
            if e <= 0.04045 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        }
        1 => e.powf(2.2),
        2 => e.powf(2.4),
        3 | 5 => e,
        _ => {
            let p = e.powf(1.0 / PQ_M2);
            ((p - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * p)).powf(1.0 / PQ_M1)
        }
    };
    s * v
}

fn encode(l: f32, tf: u32) -> f32 {
    let (s, l) = (l.signum(), l.abs());
    let v = match tf {
        0 => {
            if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            }
        }
        1 => l.powf(1.0 / 2.2),
        2 => l.powf(1.0 / 2.4),
        3 | 5 => l,
        _ => {
            let p = l.powf(PQ_M1);
            ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
        }
    };
    s * v
}

/// Bradford chromatic adaptation from one white point to another, in XYZ.
fn adapt(src: [f32; 2], dst: [f32; 2]) -> [[f64; 3]; 3] {
    if src == dst {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    const B: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let xyz = |c: [f32; 2]| {
        let (x, y) = (c[0] as f64, c[1] as f64);
        [x / y, 1.0, (1.0 - x - y) / y]
    };
    let s = mul_vec(&B, xyz(src));
    let d = mul_vec(&B, xyz(dst));
    let scale = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
    mul(&invert(&B), &mul(&scale, &B))
}

fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn mul_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}

fn invert(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    [
        [c(1, 1, 2, 2) / det, -c(0, 1, 2, 2) / det, c(0, 1, 1, 2) / det],
        [-c(1, 0, 2, 2) / det, c(0, 0, 2, 2) / det, -c(0, 0, 1, 2) / det],
        [c(1, 0, 2, 1) / det, -c(0, 0, 2, 1) / det, c(0, 0, 1, 1) / det],
    ]
}

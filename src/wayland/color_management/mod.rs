//! Color management (`wp_color_management_v1`, version 1).
//!
//! Clients describe the colorimetry of their surfaces with parametric image descriptions; the
//! description becomes double-buffered surface state, read with [`surface_color`]. The compositor
//! states what every output scans out ([`ColorManagementHandler::output_color`]) and the
//! description it prefers surfaces to use ([`ColorManagementState::set_preferred`]).
//!
//! Supported: the perceptual intent, parametric descriptions with named or custom primaries, the
//! sRGB, gamma 2.2, BT.1886, linear and PQ transfer functions, luminances and mastering display
//! metadata. ICC profiles, power-law transfer functions and the Windows scRGB description are not
//! supported.

use std::sync::Mutex;

use wayland_protocols::wp::color_management::v1::server::{
    wp_color_management_output_v1::WpColorManagementOutputV1,
    wp_color_management_surface_feedback_v1::WpColorManagementSurfaceFeedbackV1,
    wp_color_management_surface_v1::WpColorManagementSurfaceV1,
    wp_color_manager_v1::{self, WpColorManagerV1},
    wp_image_description_creator_icc_v1::WpImageDescriptionCreatorIccV1,
    wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1,
    wp_image_description_info_v1::WpImageDescriptionInfoV1,
    wp_image_description_v1::WpImageDescriptionV1,
};
use wayland_server::{
    Dispatch, DisplayHandle, GlobalDispatch, Resource, Weak, backend::GlobalId,
    protocol::wl_surface::WlSurface,
};

use super::compositor::{Cacheable, SurfaceData};
use crate::{
    backend::renderer::colorimetry::{ColorDescription, Luminances, Primaries, TransferFunction},
    output::Output,
};

mod dispatch;

/// The surface's image description, double-buffered.
#[derive(Debug, Clone, Copy, Default)]
pub struct ColorManagementSurfaceCachedState {
    description: Option<ColorDescription>,
}

impl ColorManagementSurfaceCachedState {
    /// The description set by the client, `None` for an undescribed (sRGB) surface.
    pub fn description(&self) -> Option<ColorDescription> {
        self.description
    }
}

impl Cacheable for ColorManagementSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        *self
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

/// The committed colour description of a surface.
pub fn surface_color(states: &SurfaceData) -> Option<ColorDescription> {
    states
        .cached_state
        .get::<ColorManagementSurfaceCachedState>()
        .current()
        .description
}

/// Marks a surface that has a `wp_color_management_surface_v1`.
#[derive(Debug, Default)]
struct SurfaceTaken(Mutex<bool>);

/// User data of `wp_color_management_surface_v1` and `wp_color_management_surface_feedback_v1`.
#[derive(Debug)]
pub struct ColorSurfaceUserData(Weak<WlSurface>);

/// User data of `wp_color_management_output_v1`.
#[derive(Debug)]
pub struct ColorOutputUserData(Option<Output>);

/// User data of `wp_image_description_v1`: the description, `None` when creating it failed, and
/// whether `get_information` is allowed.
#[derive(Debug)]
pub struct ImageDescriptionUserData {
    description: Option<ColorDescription>,
    info: bool,
}

/// Parameters collected by `wp_image_description_creator_params_v1`.
#[derive(Debug, Default)]
pub struct ParamsUserData(Mutex<Params>);

#[derive(Debug, Default)]
struct Params {
    transfer: Option<TransferFunction>,
    primaries: Option<Primaries>,
    luminances: Option<Luminances>,
    mastering_primaries: Option<Primaries>,
    mastering_luminance: Option<(f32, f32)>,
    max_cll: Option<u32>,
    max_fall: Option<u32>,
}

/// State of the color management global.
#[derive(Debug)]
pub struct ColorManagementState {
    global: GlobalId,
    /// Description surfaces are asked to use.
    preferred: ColorDescription,
    /// Identities handed out to descriptions, equal descriptions share one.
    identities: Vec<ColorDescription>,
    feedbacks: Vec<WpColorManagementSurfaceFeedbackV1>,
    /// Information objects waiting for their events, see [`Self::send_pending`].
    pending_info: Vec<(WpImageDescriptionInfoV1, ColorDescription)>,
}

/// Compositor side of color management.
pub trait ColorManagementHandler {
    /// The state of the global.
    fn color_management_state(&mut self) -> &mut ColorManagementState;
    /// What the values scanned out to `output` mean.
    fn output_color(&self, output: &Output) -> ColorDescription;
}

impl ColorManagementState {
    /// Creates the global; surfaces are asked to use `preferred`.
    pub fn new<D>(display: &DisplayHandle, preferred: ColorDescription) -> Self
    where
        D: GlobalDispatch<WpColorManagerV1, ()>
            + Dispatch<WpColorManagerV1, ()>
            + Dispatch<WpColorManagementOutputV1, ColorOutputUserData>
            + Dispatch<WpColorManagementSurfaceV1, ColorSurfaceUserData>
            + Dispatch<WpColorManagementSurfaceFeedbackV1, ColorSurfaceUserData>
            + Dispatch<WpImageDescriptionCreatorIccV1, ()>
            + Dispatch<WpImageDescriptionCreatorParamsV1, ParamsUserData>
            + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
            + Dispatch<WpImageDescriptionInfoV1, ()>
            + ColorManagementHandler
            + 'static,
    {
        let global = display.create_global::<D, WpColorManagerV1, _>(1, ());
        Self {
            global,
            preferred,
            identities: vec![preferred],
            feedbacks: Vec::new(),
            pending_info: Vec::new(),
        }
    }

    /// The global.
    pub fn global(&self) -> GlobalId {
        self.global.clone()
    }

    /// Changes the description surfaces are asked to use and tells the clients.
    pub fn set_preferred(&mut self, preferred: ColorDescription) {
        if preferred == self.preferred {
            return;
        }
        self.preferred = preferred;
        let identity = self.identity(&preferred);
        self.feedbacks.retain(|feedback| feedback.is_alive());
        for feedback in &self.feedbacks {
            feedback.preferred_changed(identity);
        }
    }

    /// Sends the events of the information objects created since the last call. `done` destroys
    /// the object, which libwayland-backed dispatch cannot do inside the request that creates it,
    /// so compositors call this after dispatching clients.
    pub fn send_pending(&mut self) {
        for (info, description) in self.pending_info.drain(..) {
            if info.is_alive() {
                dispatch::send_information(&info, &description);
            }
        }
    }

    /// The identity of a description: equal descriptions share one; it is never 0.
    fn identity(&mut self, description: &ColorDescription) -> u32 {
        match self.identities.iter().position(|d| d == description) {
            Some(index) => index as u32 + 1,
            None => {
                self.identities.push(*description);
                self.identities.len() as u32
            }
        }
    }
}

fn named_primaries(named: wp_color_manager_v1::Primaries) -> Option<Primaries> {
    use wp_color_manager_v1::Primaries as P;
    let primaries = |r: [f32; 2], g: [f32; 2], b: [f32; 2], w: [f32; 2]| Primaries {
        red: r,
        green: g,
        blue: b,
        white: w,
    };
    const D65: [f32; 2] = [0.3127, 0.3290];
    const C: [f32; 2] = [0.310, 0.316];
    Some(match named {
        P::Srgb => Primaries::SRGB,
        P::DisplayP3 => Primaries::DISPLAY_P3,
        P::Bt2020 => Primaries::BT2020,
        P::DciP3 => primaries([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], [0.314, 0.351]),
        P::AdobeRgb => primaries([0.64, 0.33], [0.21, 0.71], [0.15, 0.06], D65),
        P::Pal => primaries([0.64, 0.33], [0.29, 0.60], [0.15, 0.06], D65),
        P::PalM => primaries([0.67, 0.33], [0.21, 0.71], [0.14, 0.08], C),
        P::Ntsc => primaries([0.630, 0.340], [0.310, 0.595], [0.155, 0.070], D65),
        P::GenericFilm => primaries([0.681, 0.319], [0.243, 0.692], [0.145, 0.049], C),
        _ => return None,
    })
}

/// Named primaries advertised, in the order they are matched when describing.
const SUPPORTED_PRIMARIES: [wp_color_manager_v1::Primaries; 9] = [
    wp_color_manager_v1::Primaries::Srgb,
    wp_color_manager_v1::Primaries::DisplayP3,
    wp_color_manager_v1::Primaries::Bt2020,
    wp_color_manager_v1::Primaries::DciP3,
    wp_color_manager_v1::Primaries::AdobeRgb,
    wp_color_manager_v1::Primaries::Pal,
    wp_color_manager_v1::Primaries::PalM,
    wp_color_manager_v1::Primaries::Ntsc,
    wp_color_manager_v1::Primaries::GenericFilm,
];

fn named_transfer(named: wp_color_manager_v1::TransferFunction) -> Option<TransferFunction> {
    use wp_color_manager_v1::TransferFunction as T;
    Some(match named {
        T::Srgb | T::ExtSrgb => TransferFunction::Srgb,
        T::Gamma22 => TransferFunction::Gamma22,
        T::Bt1886 => TransferFunction::Bt1886,
        T::ExtLinear => TransferFunction::Linear,
        T::St2084Pq => TransferFunction::St2084Pq,
        _ => return None,
    })
}

const SUPPORTED_TRANSFERS: [wp_color_manager_v1::TransferFunction; 6] = [
    wp_color_manager_v1::TransferFunction::Srgb,
    wp_color_manager_v1::TransferFunction::ExtSrgb,
    wp_color_manager_v1::TransferFunction::Gamma22,
    wp_color_manager_v1::TransferFunction::Bt1886,
    wp_color_manager_v1::TransferFunction::ExtLinear,
    wp_color_manager_v1::TransferFunction::St2084Pq,
];

/// Default luminances of a transfer function, from the protocol: sRGB's for the SDR ones,
/// BT.2408's for PQ.
fn default_luminances(transfer: TransferFunction) -> Luminances {
    match transfer {
        TransferFunction::St2084Pq => ColorDescription::BT2100_PQ.luminances,
        TransferFunction::Bt1886 => Luminances {
            min: 0.01,
            max: 100.0,
            reference: 100.0,
        },
        _ => ColorDescription::SRGB.luminances,
    }
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! delegate_color_management {
    ($(@<$( $lt:tt $( : $clt:tt $(+ $dlt:tt )* )? ),+>)? $ty: ty) => {
        type __WpColorManagerV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_manager_v1::WpColorManagerV1;
        type __WpColorManagementOutputV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_output_v1::WpColorManagementOutputV1;
        type __WpColorManagementSurfaceV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
        type __WpColorManagementSurfaceFeedbackV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_feedback_v1::WpColorManagementSurfaceFeedbackV1;
        type __WpImageDescriptionCreatorIccV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_icc_v1::WpImageDescriptionCreatorIccV1;
        type __WpImageDescriptionCreatorParamsV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1;
        type __WpImageDescriptionV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_v1::WpImageDescriptionV1;
        type __WpImageDescriptionInfoV1 =
            $crate::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_info_v1::WpImageDescriptionInfoV1;

        $crate::reexports::wayland_server::delegate_global_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpColorManagerV1: ()] => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpColorManagerV1: ()] => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpColorManagementOutputV1: $crate::wayland::color_management::ColorOutputUserData]
                => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpColorManagementSurfaceV1: $crate::wayland::color_management::ColorSurfaceUserData]
                => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpColorManagementSurfaceFeedbackV1: $crate::wayland::color_management::ColorSurfaceUserData]
                => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpImageDescriptionCreatorIccV1: ()] => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpImageDescriptionCreatorParamsV1: $crate::wayland::color_management::ParamsUserData]
                => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpImageDescriptionV1: $crate::wayland::color_management::ImageDescriptionUserData]
                => $crate::wayland::color_management::ColorManagementState
        );
        $crate::reexports::wayland_server::delegate_dispatch!($(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)? $ty:
            [__WpImageDescriptionInfoV1: ()] => $crate::wayland::color_management::ColorManagementState
        );
    };
}

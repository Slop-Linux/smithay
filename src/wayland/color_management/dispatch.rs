use wayland_protocols::wp::color_management::v1::server::{
    wp_color_management_output_v1::{self, WpColorManagementOutputV1},
    wp_color_management_surface_feedback_v1::{self, WpColorManagementSurfaceFeedbackV1},
    wp_color_management_surface_v1::{self, WpColorManagementSurfaceV1},
    wp_color_manager_v1::{self, WpColorManagerV1},
    wp_image_description_creator_icc_v1::{self, WpImageDescriptionCreatorIccV1},
    wp_image_description_creator_params_v1::{self, WpImageDescriptionCreatorParamsV1},
    wp_image_description_info_v1::{self, WpImageDescriptionInfoV1},
    wp_image_description_v1::{self, WpImageDescriptionV1},
};
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource};

use super::{
    ColorManagementHandler, ColorManagementState, ColorManagementSurfaceCachedState, ColorOutputUserData,
    ColorSurfaceUserData, ImageDescriptionUserData, Params, ParamsUserData, SUPPORTED_PRIMARIES,
    SUPPORTED_TRANSFERS, SurfaceTaken, default_luminances, named_primaries, named_transfer,
};
use crate::{
    backend::renderer::colorimetry::{ColorDescription, Luminances, Primaries, TransferFunction},
    output::Output,
    wayland::compositor,
};

impl<D> GlobalDispatch<WpColorManagerV1, (), D> for ColorManagementState
where
    D: Dispatch<WpColorManagerV1, ()> + 'static,
{
    fn bind(
        _state: &mut D,
        _: &DisplayHandle,
        _: &Client,
        resource: New<WpColorManagerV1>,
        _: &(),
        data_init: &mut DataInit<'_, D>,
    ) {
        let manager = data_init.init(resource, ());
        manager.supported_intent(wp_color_manager_v1::RenderIntent::Perceptual);
        for feature in [
            wp_color_manager_v1::Feature::Parametric,
            wp_color_manager_v1::Feature::SetPrimaries,
            wp_color_manager_v1::Feature::SetLuminances,
            wp_color_manager_v1::Feature::SetMasteringDisplayPrimaries,
        ] {
            manager.supported_feature(feature);
        }
        for tf in SUPPORTED_TRANSFERS {
            manager.supported_tf_named(tf);
        }
        for primaries in SUPPORTED_PRIMARIES {
            manager.supported_primaries_named(primaries);
        }
        manager.done();
    }
}

/// Creates a `wp_image_description_v1` and sends `ready` or, for `None`, `failed`.
fn init_description<D>(
    state: &mut D,
    id: New<WpImageDescriptionV1>,
    description: Option<ColorDescription>,
    info: bool,
    data_init: &mut DataInit<'_, D>,
) where
    D: Dispatch<WpImageDescriptionV1, ImageDescriptionUserData> + ColorManagementHandler + 'static,
{
    let resource = data_init.init(id, ImageDescriptionUserData { description, info });
    match description {
        Some(description) => {
            let identity = state.color_management_state().identity(&description);
            resource.ready(identity);
        }
        None => resource.failed(
            wp_image_description_v1::Cause::Unsupported,
            "unsupported image description".into(),
        ),
    }
}

impl<D> Dispatch<WpColorManagerV1, (), D> for ColorManagementState
where
    D: Dispatch<WpColorManagerV1, ()>
        + Dispatch<WpColorManagementOutputV1, ColorOutputUserData>
        + Dispatch<WpColorManagementSurfaceV1, ColorSurfaceUserData>
        + Dispatch<WpColorManagementSurfaceFeedbackV1, ColorSurfaceUserData>
        + Dispatch<WpImageDescriptionCreatorIccV1, ()>
        + Dispatch<WpImageDescriptionCreatorParamsV1, ParamsUserData>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        state: &mut D,
        _: &Client,
        manager: &WpColorManagerV1,
        request: wp_color_manager_v1::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_manager_v1::Request::GetOutput { id, output } => {
                data_init.init(id, ColorOutputUserData(Output::from_resource(&output)));
            }
            wp_color_manager_v1::Request::GetSurface { id, surface } => {
                let taken = compositor::with_states(&surface, |states| {
                    let taken = states.data_map.get_or_insert_threadsafe(SurfaceTaken::default);
                    std::mem::replace(&mut *taken.0.lock().unwrap(), true)
                });
                if taken {
                    manager.post_error(
                        wp_color_manager_v1::Error::SurfaceExists,
                        "the surface already has a color management object",
                    );
                }
                data_init.init(id, ColorSurfaceUserData(surface.downgrade()));
            }
            wp_color_manager_v1::Request::GetSurfaceFeedback { id, surface } => {
                let feedback = data_init.init(id, ColorSurfaceUserData(surface.downgrade()));
                state.color_management_state().feedbacks.push(feedback);
            }
            wp_color_manager_v1::Request::CreateIccCreator { obj } => {
                data_init.init(obj, ());
                manager.post_error(
                    wp_color_manager_v1::Error::UnsupportedFeature,
                    "ICC profiles are not supported",
                );
            }
            wp_color_manager_v1::Request::CreateParametricCreator { obj } => {
                data_init.init(obj, ParamsUserData::default());
            }
            wp_color_manager_v1::Request::CreateWindowsScrgb { image_description } => {
                data_init.init(
                    image_description,
                    ImageDescriptionUserData {
                        description: None,
                        info: false,
                    },
                );
                manager.post_error(
                    wp_color_manager_v1::Error::UnsupportedFeature,
                    "the Windows scRGB description is not supported",
                );
            }
            wp_color_manager_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch<WpColorManagementOutputV1, ColorOutputUserData, D> for ColorManagementState
where
    D: Dispatch<WpColorManagementOutputV1, ColorOutputUserData>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        state: &mut D,
        _: &Client,
        _: &WpColorManagementOutputV1,
        request: wp_color_management_output_v1::Request,
        data: &ColorOutputUserData,
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_management_output_v1::Request::GetImageDescription { image_description } => {
                match &data.0 {
                    Some(output) => {
                        let description = state.output_color(output);
                        init_description(state, image_description, Some(description), true, data_init);
                    }
                    None => {
                        let resource = data_init.init(
                            image_description,
                            ImageDescriptionUserData {
                                description: None,
                                info: false,
                            },
                        );
                        resource.failed(wp_image_description_v1::Cause::NoOutput, "the output is gone".into());
                    }
                }
            }
            wp_color_management_output_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch<WpColorManagementSurfaceV1, ColorSurfaceUserData, D> for ColorManagementState
where
    D: Dispatch<WpColorManagementSurfaceV1, ColorSurfaceUserData> + 'static,
{
    fn request(
        _state: &mut D,
        _: &Client,
        resource: &WpColorManagementSurfaceV1,
        request: wp_color_management_surface_v1::Request,
        data: &ColorSurfaceUserData,
        _: &DisplayHandle,
        _: &mut DataInit<'_, D>,
    ) {
        let surface = data.0.upgrade().ok();
        let set = |description: Option<ColorDescription>| {
            if let Some(surface) = &surface {
                compositor::with_states(surface, |states| {
                    states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>()
                        .pending()
                        .description = description;
                });
            }
        };
        match request {
            wp_color_management_surface_v1::Request::SetImageDescription {
                image_description,
                render_intent,
            } => {
                if surface.is_none() {
                    resource.post_error(wp_color_management_surface_v1::Error::Inert, "the surface is gone");
                    return;
                }
                if render_intent.into_result().ok() != Some(wp_color_manager_v1::RenderIntent::Perceptual) {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::RenderIntent,
                        "only the perceptual intent is supported",
                    );
                    return;
                }
                let Some(description) = image_description
                    .data::<ImageDescriptionUserData>()
                    .and_then(|data| data.description)
                else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::ImageDescription,
                        "the image description is not ready",
                    );
                    return;
                };
                set(Some(description));
            }
            wp_color_management_surface_v1::Request::UnsetImageDescription => {
                if surface.is_none() {
                    resource.post_error(wp_color_management_surface_v1::Error::Inert, "the surface is gone");
                    return;
                }
                set(None);
            }
            wp_color_management_surface_v1::Request::Destroy => {
                set(None);
                if let Some(surface) = &surface {
                    compositor::with_states(surface, |states| {
                        if let Some(taken) = states.data_map.get::<SurfaceTaken>() {
                            *taken.0.lock().unwrap() = false;
                        }
                    });
                }
            }
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch<WpColorManagementSurfaceFeedbackV1, ColorSurfaceUserData, D> for ColorManagementState
where
    D: Dispatch<WpColorManagementSurfaceFeedbackV1, ColorSurfaceUserData>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        state: &mut D,
        _: &Client,
        resource: &WpColorManagementSurfaceFeedbackV1,
        request: wp_color_management_surface_feedback_v1::Request,
        data: &ColorSurfaceUserData,
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_color_management_surface_feedback_v1::Request::GetPreferred { image_description }
            | wp_color_management_surface_feedback_v1::Request::GetPreferredParametric { image_description } => {
                if !data.0.is_alive() {
                    data_init.init(
                        image_description,
                        ImageDescriptionUserData {
                            description: None,
                            info: false,
                        },
                    );
                    resource.post_error(
                        wp_color_management_surface_feedback_v1::Error::Inert,
                        "the surface is gone",
                    );
                    return;
                }
                let preferred = state.color_management_state().preferred;
                init_description(state, image_description, Some(preferred), true, data_init);
            }
            wp_color_management_surface_feedback_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut D,
        _: wayland_server::backend::ClientId,
        resource: &WpColorManagementSurfaceFeedbackV1,
        _: &ColorSurfaceUserData,
    ) {
        state
            .color_management_state()
            .feedbacks
            .retain(|feedback| feedback != resource);
    }
}

impl<D> Dispatch<WpImageDescriptionCreatorIccV1, (), D> for ColorManagementState
where
    D: Dispatch<WpImageDescriptionCreatorIccV1, ()>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + 'static,
{
    fn request(
        _state: &mut D,
        _: &Client,
        _: &WpImageDescriptionCreatorIccV1,
        request: wp_image_description_creator_icc_v1::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        if let wp_image_description_creator_icc_v1::Request::Create { image_description } = request {
            let resource = data_init.init(
                image_description,
                ImageDescriptionUserData {
                    description: None,
                    info: false,
                },
            );
            resource.failed(
                wp_image_description_v1::Cause::Unsupported,
                "ICC profiles are not supported".into(),
            );
        }
    }
}

fn chromaticities(values: [i32; 8]) -> Primaries {
    let c = |i: usize| [values[i] as f32 / 1e6, values[i + 1] as f32 / 1e6];
    Primaries {
        red: c(0),
        green: c(2),
        blue: c(4),
        white: c(6),
    }
}

impl<D> Dispatch<WpImageDescriptionCreatorParamsV1, ParamsUserData, D> for ColorManagementState
where
    D: Dispatch<WpImageDescriptionCreatorParamsV1, ParamsUserData>
        + Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        state: &mut D,
        _: &Client,
        resource: &WpImageDescriptionCreatorParamsV1,
        request: wp_image_description_creator_params_v1::Request,
        data: &ParamsUserData,
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        use wp_image_description_creator_params_v1::{Error, Request};
        let mut params = data.0.lock().unwrap();
        let already_set = || resource.post_error(Error::AlreadySet, "the property is already set");
        match request {
            Request::SetTfNamed { tf } => {
                let Some(transfer) = tf.into_result().ok().and_then(named_transfer) else {
                    resource.post_error(Error::InvalidTf, "unsupported transfer function");
                    return;
                };
                if params.transfer.replace(transfer).is_some() {
                    already_set();
                }
            }
            Request::SetTfPower { .. } => {
                resource.post_error(Error::UnsupportedFeature, "power transfer functions are not supported");
            }
            Request::SetPrimariesNamed { primaries } => {
                let Some(primaries) = primaries.into_result().ok().and_then(named_primaries) else {
                    resource.post_error(Error::InvalidPrimariesNamed, "unsupported primaries");
                    return;
                };
                if params.primaries.replace(primaries).is_some() {
                    already_set();
                }
            }
            Request::SetPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                let primaries = chromaticities([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]);
                if params.primaries.replace(primaries).is_some() {
                    already_set();
                }
            }
            Request::SetLuminances {
                min_lum,
                max_lum,
                reference_lum,
            } => {
                let min = min_lum as f32 / 10000.0;
                if max_lum as f32 <= min || reference_lum as f32 <= min {
                    resource.post_error(Error::InvalidLuminance, "max and reference must exceed min");
                    return;
                }
                let luminances = Luminances {
                    min,
                    max: max_lum as f32,
                    reference: reference_lum as f32,
                };
                if params.luminances.replace(luminances).is_some() {
                    already_set();
                }
            }
            Request::SetMasteringDisplayPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                let primaries = chromaticities([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]);
                if params.mastering_primaries.replace(primaries).is_some() {
                    already_set();
                }
            }
            Request::SetMasteringLuminance { min_lum, max_lum } => {
                let min = min_lum as f32 / 10000.0;
                if max_lum as f32 <= min {
                    resource.post_error(Error::InvalidLuminance, "max must exceed min");
                    return;
                }
                if params.mastering_luminance.replace((min, max_lum as f32)).is_some() {
                    already_set();
                }
            }
            Request::SetMaxCll { max_cll } => {
                if params.max_cll.replace(max_cll).is_some() {
                    already_set();
                }
            }
            Request::SetMaxFall { max_fall } => {
                if params.max_fall.replace(max_fall).is_some() {
                    already_set();
                }
            }
            Request::Create { image_description } => {
                let Params {
                    transfer,
                    primaries,
                    luminances,
                    mastering_luminance,
                    max_cll,
                    max_fall,
                    ..
                } = std::mem::take(&mut *params);
                drop(params);
                let (Some(transfer), Some(primaries)) = (transfer, primaries) else {
                    data_init.init(
                        image_description,
                        ImageDescriptionUserData {
                            description: None,
                            info: false,
                        },
                    );
                    resource.post_error(Error::IncompleteSet, "transfer function and primaries are required");
                    return;
                };
                if let (Some(cll), Some(fall)) = (max_cll, max_fall)
                    && fall > cll
                {
                    data_init.init(
                        image_description,
                        ImageDescriptionUserData {
                            description: None,
                            info: false,
                        },
                    );
                    resource.post_error(Error::InvalidLuminance, "max_fall exceeds max_cll");
                    return;
                }
                let mut luminances = luminances.unwrap_or_else(|| default_luminances(transfer));
                if transfer == TransferFunction::St2084Pq {
                    // PQ encodes up to min + 10000 cd/m²; the content reaches the brightest of
                    // its mastering display and its light level.
                    luminances.max = mastering_luminance
                        .map(|(_, max)| max)
                        .into_iter()
                        .chain(max_cll.map(|cll| cll as f32))
                        .fold(None, |a: Option<f32>, b| Some(a.map_or(b, |a| a.min(b))))
                        .unwrap_or(luminances.min + 10000.0);
                }
                let description = ColorDescription {
                    primaries,
                    transfer,
                    luminances,
                };
                init_description(state, image_description, Some(description), false, data_init);
            }
            _ => unreachable!(),
        }
    }
}

/// Encodes chromaticities as the protocol's integers.
fn encode_primaries(p: &Primaries) -> [i32; 8] {
    let c = |v: f32| (v * 1e6).round() as i32;
    [
        c(p.red[0]),
        c(p.red[1]),
        c(p.green[0]),
        c(p.green[1]),
        c(p.blue[0]),
        c(p.blue[1]),
        c(p.white[0]),
        c(p.white[1]),
    ]
}

impl<D> Dispatch<WpImageDescriptionV1, ImageDescriptionUserData, D> for ColorManagementState
where
    D: Dispatch<WpImageDescriptionV1, ImageDescriptionUserData>
        + Dispatch<WpImageDescriptionInfoV1, ()>
        + ColorManagementHandler
        + 'static,
{
    fn request(
        state: &mut D,
        _: &Client,
        resource: &WpImageDescriptionV1,
        request: wp_image_description_v1::Request,
        data: &ImageDescriptionUserData,
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_image_description_v1::Request::GetInformation { information } => {
                let info = data_init.init(information, ());
                let Some(description) = data.description else {
                    resource.post_error(wp_image_description_v1::Error::NotReady, "the description failed");
                    return;
                };
                if !data.info {
                    resource.post_error(
                        wp_image_description_v1::Error::NoInformation,
                        "the description does not allow get_information",
                    );
                    return;
                }
                state.color_management_state().pending_info.push((info, description));
            }
            wp_image_description_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}

pub(super) fn send_information(info: &WpImageDescriptionInfoV1, description: &ColorDescription) {
    let [r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y] = encode_primaries(&description.primaries);
    info.primaries(r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y);
    if let Some(named) = SUPPORTED_PRIMARIES
        .into_iter()
        .find(|named| named_primaries(*named) == Some(description.primaries))
    {
        info.primaries_named(named);
    }
    let tf = match description.transfer {
        TransferFunction::Srgb => wp_color_manager_v1::TransferFunction::Srgb,
        TransferFunction::Gamma22 => wp_color_manager_v1::TransferFunction::Gamma22,
        TransferFunction::Bt1886 => wp_color_manager_v1::TransferFunction::Bt1886,
        TransferFunction::Linear | TransferFunction::Edr => wp_color_manager_v1::TransferFunction::ExtLinear,
        TransferFunction::St2084Pq => wp_color_manager_v1::TransferFunction::St2084Pq,
    };
    info.tf_named(tf);
    let l = &description.luminances;
    let min = (l.min * 10000.0).round() as u32;
    info.luminances(min, l.max.round() as u32, l.reference.round() as u32);
    info.target_primaries(r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y);
    info.target_luminance(min, l.max.round() as u32);
    info.done();
}

impl<D> Dispatch<WpImageDescriptionInfoV1, (), D> for ColorManagementState
where
    D: Dispatch<WpImageDescriptionInfoV1, ()> + 'static,
{
    fn request(
        _state: &mut D,
        _: &Client,
        _: &WpImageDescriptionInfoV1,
        _: wp_image_description_info_v1::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, D>,
    ) {
    }
}

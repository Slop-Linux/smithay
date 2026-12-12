use std::{mem, os::fd::OwnedFd, sync::Arc};

use ash::vk;
use cgmath::{Matrix3, SquareMatrix, Vector2};
use tracing::warn;

use super::{
    attach_write_fence, ImageInner, Instance, PushConstants, VulkanError, VulkanRenderer, VulkanTarget,
    VulkanTexture, QUAD_CLIP, QUAD_TEXTURE, QUAD_TINT,
};
use crate::{
    backend::renderer::{sync::SyncPoint, Color32F, DebugFlags, Frame, FrameContext, Renderer, Texture},
    utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform},
};

#[derive(Debug)]
enum Op {
    Draw { first: u32, count: u32 },
    Clear { color: [f32; 4], rects: Vec<vk::ClearRect> },
}

/// Rounded clip of a quad in drawing space.
#[derive(Debug, Clone, Copy)]
pub struct RoundedClip {
    /// Clip rectangle in drawing space.
    pub rect: Rectangle<f32, Physical>,
    /// Corner radii (top-left, top-right, bottom-right, bottom-left).
    pub radii: [f32; 4],
}

/// Handle to the currently rendered frame during [`VulkanRenderer::render`](Renderer::render).
///
/// Draw calls append quad instances; nothing is recorded until [`Frame::finish`].
#[derive(Debug)]
pub struct VulkanFrame<'frame, 'buffer> {
    renderer: &'frame mut VulkanRenderer,
    target: &'frame mut VulkanTarget<'buffer>,
    projection: Matrix3<f32>,
    transform: Transform,
    /// Size of the output after the transform (drawing space).
    size: Size<i32, Physical>,
    instances: Vec<Instance>,
    ops: Vec<Op>,
    images: Vec<Arc<ImageInner>>,
    waits: Vec<OwnedFd>,
    finished: bool,
}

impl<'frame, 'buffer> VulkanFrame<'frame, 'buffer> {
    pub(super) fn new(
        renderer: &'frame mut VulkanRenderer,
        target: &'frame mut VulkanTarget<'buffer>,
        output_size: Size<i32, Physical>,
        transform: Transform,
    ) -> Result<Self, VulkanError> {
        if target.image.attach_view.is_none() {
            return Err(VulkanError::NotRenderable);
        }
        let size = transform.transform_size(output_size);
        let mut instances = mem::take(&mut renderer.scratch_instances);
        instances.clear();
        let mut images = mem::take(&mut renderer.scratch_images);
        images.clear();
        images.push(target.image.clone());
        Ok(VulkanFrame {
            renderer,
            target,
            projection: projection(size, transform),
            transform,
            size,
            instances,
            ops: Vec::new(),
            images,
            waits: Vec::new(),
            finished: false,
        })
    }

    /// Appends a quad. `texture` must be the texture whose slot is in `instance.texture`, if any.
    pub fn push_instance(&mut self, instance: Instance, texture: Option<&VulkanTexture>) {
        if let Some(texture) = texture {
            if !self.images.last().is_some_and(|last| Arc::ptr_eq(last, &texture.0)) {
                self.images.push(texture.0.clone());
            }
        }
        let index = self.instances.len() as u32;
        self.instances.push(instance);
        match self.ops.last_mut() {
            Some(Op::Draw { count, .. }) => *count += 1,
            _ => self.ops.push(Op::Draw { first: index, count: 1 }),
        }
    }

    /// Draws `texture` mapped by `tex_matrix` (drawing space relative to `dest` → UV), limited to `damage`
    /// (relative to `dest`), optionally clipped to a rounded rectangle.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_texture(
        &mut self,
        texture: &VulkanTexture,
        tex_matrix: Matrix3<f32>,
        dest: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        alpha: f32,
        clip: Option<RoundedClip>,
    ) {
        // Rows of tex_matrix * translate(-dest.loc): UV from absolute drawing-space positions.
        let m = tex_matrix * Matrix3::from_translation(Vector2::new(-dest.loc.x as f32, -dest.loc.y as f32));
        let mut instance = Instance {
            uv_x: [m[0][0], m[1][0], m[2][0], 0.0],
            uv_y: [m[0][1], m[1][1], m[2][1], 0.0],
            texture: texture.0.slot | self.renderer.sampler_bits(),
            flags: QUAD_TEXTURE,
            alpha,
            ..Default::default()
        };
        if self.renderer.debug_flags.contains(DebugFlags::TINT) {
            instance.flags |= QUAD_TINT;
            instance.color = [0.0, 0.2, 0.0, 0.2];
        }
        if let Some(clip) = clip {
            instance.flags |= QUAD_CLIP;
            instance.clip = [clip.rect.loc.x, clip.rect.loc.y, clip.rect.size.w, clip.rect.size.h];
            instance.radii = clip.radii;
        }
        for rect in damage {
            if let Some(rect) = clamp(*rect, dest) {
                instance.rect = rect;
                self.push_instance(instance, Some(texture));
            }
        }
    }

    /// Draws a solid color over `dest`, limited to `damage` (relative to `dest`).
    pub fn draw_color(
        &mut self,
        dest: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        color: [f32; 4],
        clip: Option<RoundedClip>,
    ) {
        let mut instance = Instance {
            color,
            alpha: 1.0,
            ..Default::default()
        };
        if let Some(clip) = clip {
            instance.flags |= QUAD_CLIP;
            instance.clip = [clip.rect.loc.x, clip.rect.loc.y, clip.rect.size.w, clip.rect.size.h];
            instance.radii = clip.radii;
        }
        for rect in damage {
            if let Some(rect) = clamp(*rect, dest) {
                instance.rect = rect;
                self.push_instance(instance, None);
            }
        }
    }

    /// The projection from drawing space to clip space.
    pub fn projection(&self) -> Matrix3<f32> {
        self.projection
    }

    /// The renderer of this frame.
    pub fn renderer_mut(&mut self) -> &mut VulkanRenderer {
        self.renderer
    }

    fn finish_internal(&mut self) -> Result<SyncPoint, VulkanError> {
        if mem::replace(&mut self.finished, true) {
            return Ok(SyncPoint::signaled());
        }
        let renderer = &mut *self.renderer;
        let image = self.target.image.clone();
        let pipeline = renderer.pipeline(image.format)?;

        let buffer = if self.instances.is_empty() {
            None
        } else {
            let buffer = renderer.host_buffer(self.instances.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.instances.as_ptr() as *const u8,
                    buffer.ptr.as_ptr(),
                    mem::size_of_val(self.instances.as_slice()),
                )
            };
            Some(buffer)
        };
        let constants = PushConstants {
            proj_x: [self.projection[0][0], self.projection[1][0], self.projection[2][0], 0.0],
            proj_y: [self.projection[0][1], self.projection[1][1], self.projection[2][1], 0.0],
            instances: buffer.as_ref().map_or(0, |buffer| buffer.address),
        };

        let command_buffer = renderer.command_buffer()?;
        let mut images = mem::take(&mut self.images);
        images.sort_unstable_by_key(|image| Arc::as_ptr(image));
        images.dedup_by(|a, b| Arc::ptr_eq(a, b));
        renderer.record_acquire(command_buffer, &images);

        let raw = &renderer.dev.raw;
        let extent = vk::Extent2D {
            width: image.size.w as u32,
            height: image.size.h as u32,
        };
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(image.attach_view.unwrap())
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        unsafe {
            raw.cmd_begin_rendering(
                command_buffer,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            raw.cmd_set_viewport(
                command_buffer,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            raw.cmd_set_scissor(
                command_buffer,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                }],
            );
            raw.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
            raw.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                renderer.pipeline_layout,
                0,
                &[renderer.dev.bindless.set],
                &[],
            );
            raw.cmd_push_constants(
                command_buffer,
                renderer.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                std::slice::from_raw_parts(
                    &constants as *const PushConstants as *const u8,
                    mem::size_of::<PushConstants>(),
                ),
            );
            for op in &self.ops {
                match op {
                    Op::Draw { first, count } => raw.cmd_draw(command_buffer, 4, *count, 0, *first),
                    Op::Clear { color, rects } => {
                        let clear = [vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            color_attachment: 0,
                            clear_value: vk::ClearValue {
                                color: vk::ClearColorValue { float32: *color },
                            },
                        }];
                        raw.cmd_clear_attachments(command_buffer, &clear, rects);
                    }
                }
            }
            raw.cmd_end_rendering(command_buffer);
        }
        renderer.record_release(command_buffer, &images);
        unsafe { raw.end_command_buffer(command_buffer) }?;

        let waits = mem::take(&mut self.waits);
        let fence = renderer.submit(command_buffer, images, waits, buffer, None)?;
        if let Some(dmabuf) = self.target.dmabuf {
            attach_write_fence(dmabuf, &fence);
        }
        renderer.scratch_instances = mem::take(&mut self.instances);
        Ok(SyncPoint::from(fence))
    }
}

/// Clamps a damage rectangle (relative to `dest`) to `dest`, as an absolute quad.
fn clamp(rect: Rectangle<i32, Physical>, dest: Rectangle<i32, Physical>) -> Option<[f32; 4]> {
    let loc = rect.loc.constrain(Rectangle::from_size(dest.size));
    let size = rect.size.clamp((0, 0), (dest.size.to_point() - loc).to_size());
    (size.w > 0 && size.h > 0).then(|| {
        [
            (dest.loc.x + loc.x) as f32,
            (dest.loc.y + loc.y) as f32,
            size.w as f32,
            size.h as f32,
        ]
    })
}

/// Orthographic map of the transformed output followed by the output transform. Row 0 of the
/// framebuffer ends up at `y = -1`, Vulkan's top.
fn projection(size: Size<i32, Physical>, transform: Transform) -> Matrix3<f32> {
    let mut ortho = Matrix3::<f32>::identity();
    ortho[0][0] = 2.0 / size.w as f32;
    ortho[1][1] = -2.0 / size.h as f32;
    ortho[2][0] = -1.0;
    ortho[2][1] = 1.0;
    let flip = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    flip * transform.matrix() * ortho
}

/// Texture matrix mapping positions relative to `dest` into the UV space of `src` in `texture`.
pub fn build_texture_mat(
    src: Rectangle<f64, BufferCoord>,
    dest: Rectangle<i32, Physical>,
    texture: Size<i32, BufferCoord>,
    transform: Transform,
) -> Matrix3<f32> {
    let dst_src_size = transform.transform_size(src.size);
    let scale = dst_src_size.to_f64() / dest.size.to_f64();
    let translation = match transform {
        Transform::Normal | Transform::Flipped90 => Matrix3::identity(),
        Transform::_90 => Matrix3::from_translation(Vector2::new(0f32, dst_src_size.w as f32)),
        Transform::_180 => Matrix3::from_translation(Vector2::new(dst_src_size.w as f32, dst_src_size.h as f32)),
        Transform::_270 => Matrix3::from_translation(Vector2::new(dst_src_size.h as f32, 0f32)),
        Transform::Flipped => Matrix3::from_translation(Vector2::new(dst_src_size.w as f32, 0f32)),
        Transform::Flipped180 => Matrix3::from_translation(Vector2::new(0f32, dst_src_size.h as f32)),
        Transform::Flipped270 => {
            Matrix3::from_translation(Vector2::new(dst_src_size.h as f32, dst_src_size.w as f32))
        }
    };
    Matrix3::from_nonuniform_scale(1.0 / texture.w as f32, 1.0 / texture.h as f32)
        * Matrix3::from_translation(Vector2::new(src.loc.x as f32, src.loc.y as f32))
        * translation
        * transform.matrix()
        * Matrix3::from_nonuniform_scale(scale.x as f32, scale.y as f32)
}

impl Frame for VulkanFrame<'_, '_> {
    type Error = VulkanError;
    type TextureId = VulkanTexture;

    fn context_id(&self) -> crate::backend::renderer::ContextId<VulkanTexture> {
        self.renderer.context_id()
    }

    fn clear(&mut self, color: Color32F, at: &[Rectangle<i32, Physical>]) -> Result<(), VulkanError> {
        let bounds = Rectangle::<i32, Physical>::from_size((self.target.image.size.w, self.target.image.size.h).into());
        let rects = at
            .iter()
            .filter_map(|rect| self.transform.transform_rect_in(*rect, &self.size).intersection(bounds))
            .map(|rect| vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D {
                        x: rect.loc.x,
                        y: rect.loc.y,
                    },
                    extent: vk::Extent2D {
                        width: rect.size.w as u32,
                        height: rect.size.h as u32,
                    },
                },
                base_array_layer: 0,
                layer_count: 1,
            })
            .collect::<Vec<_>>();
        if !rects.is_empty() {
            self.ops.push(Op::Clear {
                color: color.components(),
                rects,
            });
        }
        Ok(())
    }

    fn draw_solid(
        &mut self,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        color: Color32F,
    ) -> Result<(), VulkanError> {
        self.draw_color(dst, damage, color.components(), None);
        Ok(())
    }

    fn render_texture_from_to(
        &mut self,
        texture: &VulkanTexture,
        src: Rectangle<f64, BufferCoord>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        src_transform: Transform,
        alpha: f32,
    ) -> Result<(), VulkanError> {
        let tex_size = texture.size();
        if src.size.is_empty() || tex_size.is_empty() || dst.size.is_empty() {
            return Ok(());
        }
        let mut tex_mat = build_texture_mat(src, dst, tex_size, src_transform);
        if texture.0.y_inverted {
            tex_mat = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0) * tex_mat;
        }
        self.draw_texture(texture, tex_mat, dst, damage, alpha, None);
        Ok(())
    }

    fn transformation(&self) -> Transform {
        self.transform
    }

    fn output_size(&self) -> Size<i32, Physical> {
        self.size
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), VulkanError> {
        match sync.export() {
            Some(fd) => {
                self.waits.push(fd);
                Ok(())
            }
            None => sync.wait().map_err(|_| VulkanError::SyncInterrupted),
        }
    }

    fn finish(mut self) -> Result<SyncPoint, VulkanError> {
        self.finish_internal()
    }
}

impl Drop for VulkanFrame<'_, '_> {
    fn drop(&mut self) {
        match self.finish_internal() {
            Ok(sync) => {
                let _ = sync.wait();
            }
            Err(err) => warn!("Ignored error finishing VulkanFrame on drop: {}", err),
        }
    }
}

/// Guard type wrapping the underlying [`VulkanRenderer`] of a [`VulkanFrame`].
#[derive(Debug)]
pub struct VulkanFrameGuard<'a, 'frame> {
    renderer: &'a mut &'frame mut VulkanRenderer,
}

impl AsRef<VulkanRenderer> for VulkanFrameGuard<'_, '_> {
    fn as_ref(&self) -> &VulkanRenderer {
        self.renderer
    }
}

impl AsMut<VulkanRenderer> for VulkanFrameGuard<'_, '_> {
    fn as_mut(&mut self) -> &mut VulkanRenderer {
        self.renderer
    }
}

impl<'a, 'frame, 'buffer> FrameContext<'a, 'frame, 'buffer, VulkanRenderer> for VulkanFrame<'frame, 'buffer>
where
    'frame: 'a,
{
    type Guard = VulkanFrameGuard<'a, 'frame>;

    fn renderer(&'a mut self) -> Self::Guard {
        VulkanFrameGuard {
            renderer: &mut self.renderer,
        }
    }
}

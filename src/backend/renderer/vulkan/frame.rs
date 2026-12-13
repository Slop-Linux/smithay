use std::{
    mem,
    os::fd::OwnedFd,
    sync::{atomic::Ordering, Arc},
};

use ash::vk;
use cgmath::{Matrix3, SquareMatrix, Vector2};
use tracing::warn;

use super::{
    attach_write_fence, ImageInner, Instance, PushConstants, VulkanError, VulkanPipeline, VulkanRenderer,
    VulkanTarget, VulkanTexture, COLOR_LAYERS, QUAD_CLIP, QUAD_TEXTURE, QUAD_TINT,
};
use crate::{
    backend::renderer::{sync::SyncPoint, Color32F, DebugFlags, Frame, FrameContext, Renderer, Texture},
    utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform},
};

#[derive(Debug)]
enum Op {
    Draw {
        pipeline: VulkanPipeline,
        offset: usize,
        stride: usize,
        count: u32,
        proj: [[f32; 4]; 2],
        /// Colour id of the image drawn into.
        target: u32,
    },
    Clear {
        color: [f32; 4],
        rects: Vec<vk::ClearRect>,
    },
    /// Switches the render target, optionally clearing all of it.
    Target {
        image: Arc<ImageInner>,
        clear: Option<[f32; 4]>,
    },
    /// Copies between images outside of rendering.
    Blit {
        src: Arc<ImageInner>,
        src_rect: Rectangle<i32, BufferCoord>,
        dst: Arc<ImageInner>,
        dst_rect: Rectangle<i32, BufferCoord>,
        filter: vk::Filter,
    },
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
/// Draw calls append instances; nothing is recorded until [`Frame::finish`].
#[derive(Debug)]
pub struct VulkanFrame<'frame, 'buffer> {
    renderer: &'frame mut VulkanRenderer,
    target: &'frame mut VulkanTarget<'buffer>,
    projection: Matrix3<f32>,
    transform: Transform,
    /// Size of the output after the transform (drawing space).
    size: Size<i32, Physical>,
    /// Image drawn into, with the projection of the output saved while an offscreen target is active.
    current: Arc<ImageInner>,
    /// Image the frame composes in: the target, or the renderer's output scene.
    base: Arc<ImageInner>,
    /// Colour id the scene is encoded into when the frame composes in one.
    encode: Option<u32>,
    /// Colour ids of the image the frame composes in and of the image currently drawn into.
    target_color: u32,
    current_color: u32,
    saved_projection: Option<Matrix3<f32>>,
    clip: Option<RoundedClip>,
    instances: Vec<u8>,
    ops: Vec<Op>,
    images: Vec<Arc<ImageInner>>,
    waits: Vec<OwnedFd>,
    finished: bool,
}

fn proj_rows(m: &Matrix3<f32>) -> [[f32; 4]; 2] {
    [[m[0][0], m[1][0], m[2][0], 0.0], [m[0][1], m[1][1], m[2][1], 0.0]]
}

fn as_bytes<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, mem::size_of::<T>()) }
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
        let output_color = renderer
            .output_color
            .unwrap_or_else(|| target.image.color.load(Ordering::Relaxed));
        let scene = renderer
            .output_scene
            .as_ref()
            .filter(|scene| scene.0.size == target.image.size)
            .map(|scene| scene.0.clone());
        let (base, target_color, encode) = match scene {
            Some(scene) => {
                images.push(scene.clone());
                let color = scene.color.load(Ordering::Relaxed);
                (scene, color, Some(output_color))
            }
            None => (target.image.clone(), output_color, None),
        };
        Ok(VulkanFrame {
            renderer,
            current: base.clone(),
            base,
            encode,
            target_color,
            current_color: target_color,
            target,
            projection: projection(size, transform),
            transform,
            size,
            saved_projection: None,
            clip: None,
            instances,
            ops: Vec::new(),
            images,
            waits: Vec::new(),
            finished: false,
        })
    }

    fn track(&mut self, image: &Arc<ImageInner>) {
        if !self.images.last().is_some_and(|last| Arc::ptr_eq(last, image)) {
            self.images.push(image.clone());
        }
    }

    /// Appends one instance of `pipeline`. `textures` are the textures the instance samples.
    pub fn draw_instance<T: Copy>(&mut self, pipeline: VulkanPipeline, instance: &T, textures: &[&VulkanTexture]) {
        for texture in textures {
            self.track(&texture.0);
        }
        let bytes = as_bytes(instance);
        let proj = proj_rows(&self.projection);
        let target = self.current_color;
        let end = self.instances.len();
        if let Some(Op::Draw {
            pipeline: last,
            offset,
            stride,
            count,
            proj: last_proj,
            target: last_target,
        }) = self.ops.last_mut()
        {
            if *last == pipeline
                && *stride == bytes.len()
                && *offset + *count as usize * *stride == end
                && *last_proj == proj
                && *last_target == target
            {
                *count += 1;
                self.instances.extend_from_slice(bytes);
                return;
            }
        }
        let offset = end.next_multiple_of(16);
        self.instances.resize(offset, 0);
        self.instances.extend_from_slice(bytes);
        self.ops.push(Op::Draw {
            pipeline,
            offset,
            stride: bytes.len(),
            count: 1,
            proj,
            target,
        });
    }

    /// Appends a quad of the built-in pipeline.
    pub fn push_instance(&mut self, instance: Instance, texture: Option<&VulkanTexture>) {
        match texture {
            Some(texture) => self.draw_instance(VulkanPipeline::QUAD, &instance, &[texture]),
            None => self.draw_instance(VulkanPipeline::QUAD, &instance, &[]),
        }
    }

    /// Redirects the following draws into `texture` (drawn upright in its own buffer space),
    /// optionally clearing it first. [`Self::end_offscreen`] returns to the frame's target.
    pub fn begin_offscreen(&mut self, texture: &VulkanTexture, clear: Option<Color32F>) -> Result<(), VulkanError> {
        if texture.0.attach_view.is_none() {
            return Err(VulkanError::NotRenderable);
        }
        self.track(&texture.0);
        let size = Size::<i32, Physical>::from((texture.0.size.w, texture.0.size.h));
        let projection = projection(size, Transform::Normal);
        self.saved_projection.get_or_insert(self.projection);
        self.projection = projection;
        self.current = texture.0.clone();
        self.current_color = texture.0.color.load(Ordering::Relaxed);
        let clear = clear.map(|color| self.from_srgb(color.components()));
        self.ops.push(Op::Target {
            image: texture.0.clone(),
            clear,
        });
        Ok(())
    }

    /// Clips the following [`Frame`] texture and solid draws to a rounded rectangle.
    pub fn set_clip(&mut self, clip: Option<RoundedClip>) {
        self.clip = clip;
    }

    /// Returns to drawing into the frame's target.
    pub fn end_offscreen(&mut self) {
        if let Some(projection) = self.saved_projection.take() {
            self.projection = projection;
        }
        self.current = self.base.clone();
        self.current_color = self.target_color;
        self.ops.push(Op::Target {
            image: self.base.clone(),
            clear: None,
        });
    }

    /// Encodes the scene into the frame's target: one quad over the whole buffer, converted
    /// from the scene's colour to the output's.
    fn encode_scene(&mut self, output_color: u32) {
        let size = self.target.image.size;
        self.ops.push(Op::Target {
            image: self.target.image.clone(),
            clear: Some([0.0, 0.0, 0.0, 1.0]),
        });
        self.projection = projection((size.w, size.h).into(), Transform::Normal);
        self.current = self.target.image.clone();
        self.current_color = output_color;
        let instance = Instance {
            rect: [0.0, 0.0, size.w as f32, size.h as f32],
            uv_x: [1.0 / size.w as f32, 0.0, 0.0, 0.0],
            uv_y: [0.0, 1.0 / size.h as f32, 0.0, 0.0],
            // Nearest: texel to pixel.
            texture: self.base.slot,
            flags: QUAD_TEXTURE,
            alpha: 1.0,
            ..Default::default()
        };
        self.draw_instance(VulkanPipeline::QUAD, &instance, &[]);
    }

    /// Copies `src_rect` of the image currently drawn into (or of `src`) to `dst_rect` of `dst`.
    pub fn blit(
        &mut self,
        src: Option<&VulkanTexture>,
        src_rect: Rectangle<i32, BufferCoord>,
        dst: &VulkanTexture,
        dst_rect: Rectangle<i32, BufferCoord>,
        filter: vk::Filter,
    ) {
        let src = src.map_or_else(|| self.current.clone(), |texture| texture.0.clone());
        self.track(&src);
        self.track(&dst.0);
        self.ops.push(Op::Blit {
            src,
            src_rect,
            dst: dst.0.clone(),
            dst_rect,
            filter,
        });
    }

    /// Converts a premultiplied sRGB colour to the description of the image drawn into.
    pub fn from_srgb(&self, color: [f32; 4]) -> [f32; 4] {
        if self.current_color == 0 {
            return color;
        }
        self.renderer.color_transform(0, self.current_color).apply(color)
    }

    /// Colour id of the image currently drawn into.
    pub fn current_color(&self) -> u32 {
        self.current_color
    }

    /// Size of the image currently drawn into, in buffer space.
    pub fn current_size(&self) -> Size<i32, BufferCoord> {
        self.current.size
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
            color: self.from_srgb(color),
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

    /// Debug flags of the renderer.
    pub fn debug_flags(&self) -> DebugFlags {
        self.renderer.debug_flags
    }

    /// The renderer of this frame.
    pub fn renderer_mut(&mut self) -> &mut VulkanRenderer {
        self.renderer
    }

    fn finish_internal(&mut self) -> Result<SyncPoint, VulkanError> {
        if mem::replace(&mut self.finished, true) {
            return Ok(SyncPoint::signaled());
        }
        if let Some(output_color) = self.encode {
            self.encode_scene(output_color);
        }
        let renderer = &mut *self.renderer;
        let dev = renderer.dev.clone();
        let raw = &dev.raw;

        let buffer = if self.instances.is_empty() {
            None
        } else {
            let buffer = renderer.host_buffer(self.instances.len())?;
            unsafe { std::ptr::copy_nonoverlapping(self.instances.as_ptr(), buffer.ptr.as_ptr(), self.instances.len()) };
            Some(buffer)
        };
        let address = buffer.as_ref().map_or(0, |buffer| buffer.address);

        let command_buffer = renderer.command_buffer()?;
        let mut images = mem::take(&mut self.images);
        images.sort_unstable_by_key(|image| Arc::as_ptr(image));
        images.dedup_by(|a, b| Arc::ptr_eq(a, b));
        renderer.record_acquire(command_buffer, &images);
        let mut buffers = Vec::new();
        renderer.record_uploads(command_buffer, &mut images, &mut buffers);
        unsafe {
            raw.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                renderer.pipeline_layout,
                0,
                &[dev.bindless.set],
                &[],
            )
        };

        let mut current = self.base.clone();
        let mut pending_clear = None;
        let mut rendering = false;
        let mut bound = None;
        for op in &self.ops {
            match op {
                Op::Target { image, clear } => {
                    if rendering {
                        unsafe { raw.cmd_end_rendering(command_buffer) };
                        rendering = false;
                        attachment_barrier(raw, command_buffer);
                    }
                    current = image.clone();
                    pending_clear = *clear;
                }
                Op::Blit {
                    src,
                    src_rect,
                    dst,
                    dst_rect,
                    filter,
                } => {
                    if rendering {
                        unsafe { raw.cmd_end_rendering(command_buffer) };
                        rendering = false;
                    }
                    attachment_barrier(raw, command_buffer);
                    let offsets = |rect: &Rectangle<i32, BufferCoord>| {
                        [
                            vk::Offset3D {
                                x: rect.loc.x,
                                y: rect.loc.y,
                                z: 0,
                            },
                            vk::Offset3D {
                                x: rect.loc.x + rect.size.w,
                                y: rect.loc.y + rect.size.h,
                                z: 1,
                            },
                        ]
                    };
                    let regions = [vk::ImageBlit2::default()
                        .src_subresource(COLOR_LAYERS)
                        .src_offsets(offsets(src_rect))
                        .dst_subresource(COLOR_LAYERS)
                        .dst_offsets(offsets(dst_rect))];
                    unsafe {
                        raw.cmd_blit_image2(
                            command_buffer,
                            &vk::BlitImageInfo2::default()
                                .src_image(src.image)
                                .src_image_layout(vk::ImageLayout::GENERAL)
                                .dst_image(dst.image)
                                .dst_image_layout(vk::ImageLayout::GENERAL)
                                .regions(&regions)
                                .filter(*filter),
                        )
                    };
                    attachment_barrier(raw, command_buffer);
                }
                Op::Draw { .. } | Op::Clear { .. } => {
                    if !rendering {
                        begin_rendering(raw, command_buffer, &current, pending_clear.take());
                        rendering = true;
                    }
                    match op {
                        Op::Draw {
                            pipeline,
                            offset,
                            count,
                            proj,
                            target,
                            ..
                        } => {
                            let handle = renderer.pipeline(*pipeline, current.format)?;
                            if bound != Some(handle) {
                                unsafe { raw.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, handle) };
                                bound = Some(handle);
                            }
                            let constants = PushConstants {
                                proj_x: proj[0],
                                proj_y: proj[1],
                                instances: address + *offset as u64,
                                colors: dev.colors.address,
                                target: *target,
                            };
                            unsafe {
                                raw.cmd_push_constants(
                                    command_buffer,
                                    renderer.pipeline_layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    as_bytes(&constants),
                                );
                                raw.cmd_draw(command_buffer, 4, *count, 0, 0);
                            }
                        }
                        Op::Clear { color, rects } => {
                            let clear = [vk::ClearAttachment {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                color_attachment: 0,
                                clear_value: vk::ClearValue {
                                    color: vk::ClearColorValue { float32: *color },
                                },
                            }];
                            unsafe { raw.cmd_clear_attachments(command_buffer, &clear, rects) };
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        if let Some(color) = pending_clear {
            begin_rendering(raw, command_buffer, &current, Some(color));
            rendering = true;
        }
        if rendering {
            unsafe { raw.cmd_end_rendering(command_buffer) };
        }
        renderer.record_release(command_buffer, &images);
        unsafe { raw.end_command_buffer(command_buffer) }?;

        let waits = mem::take(&mut self.waits);
        let fence = renderer.submit(command_buffer, images, waits, buffer, buffers)?;
        if let Some(dmabuf) = self.target.dmabuf {
            attach_write_fence(dmabuf, &fence);
        }
        renderer.scratch_instances = mem::take(&mut self.instances);
        Ok(SyncPoint::from(fence))
    }
}

/// Orders attachment writes and copies before later sampling, copies and attachment access.
fn attachment_barrier(raw: &ash::Device, command_buffer: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::BLIT)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::BLIT,
        )
        .dst_access_mask(
            vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        )];
    unsafe { raw.cmd_pipeline_barrier2(command_buffer, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
}

fn begin_rendering(raw: &ash::Device, command_buffer: vk::CommandBuffer, image: &ImageInner, clear: Option<[f32; 4]>) {
    let extent = vk::Extent2D {
        width: image.size.w as u32,
        height: image.size.h as u32,
    };
    let attachments = [vk::RenderingAttachmentInfo::default()
        .image_view(image.attach_view.unwrap())
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(if clear.is_some() {
            vk::AttachmentLoadOp::CLEAR
        } else {
            vk::AttachmentLoadOp::LOAD
        })
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear.unwrap_or_default(),
            },
        })];
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent,
    };
    unsafe {
        raw.cmd_begin_rendering(
            command_buffer,
            &vk::RenderingInfo::default()
                .render_area(area)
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
        raw.cmd_set_scissor(command_buffer, 0, &[area]);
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
            let color = if self.target_color == 0 {
                color.components()
            } else {
                self.renderer.color_transform(0, self.target_color).apply(color.components())
            };
            self.ops.push(Op::Clear { color, rects });
        }
        Ok(())
    }

    fn draw_solid(
        &mut self,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        color: Color32F,
    ) -> Result<(), VulkanError> {
        self.draw_color(dst, damage, color.components(), self.clip);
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
        self.draw_texture(texture, tex_mat, dst, damage, alpha, self.clip);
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

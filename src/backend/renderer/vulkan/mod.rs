//! Native Vulkan 1.4 renderer.
//!
//! A frame is recorded as a list of quad instances and clears. At [`Frame::finish`] the instances are
//! copied into a host-visible buffer read through a buffer device address, and each run of quads
//! between clears becomes one instanced draw of a single uber pipeline. Textures are sampled from one
//! bindless array, so draws bind nothing per quad.
//!
//! Every image lives in `VK_IMAGE_LAYOUT_GENERAL`. Dmabufs are acquired from and released to
//! `VK_QUEUE_FAMILY_FOREIGN_EXT` inside the frame's single command buffer. Memory buffers are copied
//! into a staging arena, and from it into their images at the start of the next submission. Each
//! submission signals a timeline semaphore for resource retirement and a binary semaphore exported
//! as the frame's sync_file.

use std::{
    collections::{HashMap, VecDeque},
    ffi::CStr,
    fmt,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
};

use ash::{ext, khr, vk};
use rustix::ioctl::Setter;
use tracing::{debug, info, warn};

#[cfg(feature = "wayland_frontend")]
use wayland_server::protocol::{wl_buffer, wl_shm};

use crate::{
    backend::{
        allocator::{
            dmabuf::{Dmabuf, WeakDmabuf},
            format::{has_alpha, FormatSet},
            Buffer, Format as DrmFormat, Fourcc, Modifier,
        },
        renderer::{
            colorimetry::{ColorDescription, ColorTransform},
            sync::{Fence, Interrupted, SyncPoint},
            Bind, ContextId, DebugFlags, ExportMem, ImportDma, ImportMem, Offscreen, Renderer, RendererSuper,
            Texture, TextureFilter, TextureMapping,
        },
        vulkan::{version::Version, PhysicalDevice},
    },
    utils::{Buffer as BufferCoord, Rectangle, Size},
};

#[cfg(feature = "wayland_frontend")]
use crate::{
    backend::renderer::{ImportDmaWl, ImportMemWl},
    wayland::{
        compositor::SurfaceData,
        shm::{shm_format_to_fourcc, with_buffer_contents},
    },
};

mod error;
mod frame;

pub use error::VulkanError;
pub use frame::{build_texture_mat, RoundedClip, VulkanFrame, VulkanFrameGuard};

/// Device extensions the renderer is built on (on top of Vulkan 1.4 core).
pub const REQUIRED_DEVICE_EXTENSIONS: &[&CStr] = &[
    khr::external_memory_fd::NAME,
    ext::external_memory_dma_buf::NAME,
    ext::image_drm_format_modifier::NAME,
    ext::queue_family_foreign::NAME,
    khr::external_semaphore_fd::NAME,
    khr::push_descriptor::NAME,
    ext::host_image_copy::NAME,
    ext::physical_device_drm::NAME,
];

/// Size of the bindless texture array.
const MAX_TEXTURES: u32 = 65536;

/// FourCC → (Vulkan format, alpha forced to one, bytes per pixel).
const FORMATS: &[(Fourcc, vk::Format, bool, u32)] = &[
    (Fourcc::Argb8888, vk::Format::B8G8R8A8_UNORM, false, 4),
    (Fourcc::Xrgb8888, vk::Format::B8G8R8A8_UNORM, true, 4),
    (Fourcc::Abgr8888, vk::Format::R8G8B8A8_UNORM, false, 4),
    (Fourcc::Xbgr8888, vk::Format::R8G8B8A8_UNORM, true, 4),
    (Fourcc::Argb2101010, vk::Format::A2R10G10B10_UNORM_PACK32, false, 4),
    (Fourcc::Xrgb2101010, vk::Format::A2R10G10B10_UNORM_PACK32, true, 4),
    (Fourcc::Abgr2101010, vk::Format::A2B10G10R10_UNORM_PACK32, false, 4),
    (Fourcc::Xbgr2101010, vk::Format::A2B10G10R10_UNORM_PACK32, true, 4),
    (Fourcc::Abgr16161616f, vk::Format::R16G16B16A16_SFLOAT, false, 8),
    (Fourcc::Xbgr16161616f, vk::Format::R16G16B16A16_SFLOAT, true, 8),
];

fn format_info(fourcc: Fourcc) -> Result<(vk::Format, bool, u32), VulkanError> {
    FORMATS
        .iter()
        .find(|(code, ..)| *code == fourcc)
        .map(|&(_, format, opaque, bpp)| (format, opaque, bpp))
        .ok_or(VulkanError::UnsupportedPixelFormat(fourcc))
}

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

pub(super) const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

/// `Instance.flags`: sample the texture.
pub const QUAD_TEXTURE: u32 = 1;
/// `Instance.flags`: blend the tint color over the texture.
pub const QUAD_TINT: u32 = 2;
/// `Instance.flags`: multiply by the rounded clip coverage.
pub const QUAD_CLIP: u32 = 4;

/// One quad, as read by the shaders (`shaders/common.glsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Instance {
    /// Quad in drawing space (x, y, w, h).
    pub rect: [f32; 4],
    /// First row of the drawing space → UV matrix.
    pub uv_x: [f32; 4],
    /// Second row of the drawing space → UV matrix.
    pub uv_y: [f32; 4],
    /// Solid color, or tint for textures (premultiplied).
    pub color: [f32; 4],
    /// Rounded clip rectangle in drawing space (x, y, w, h).
    pub clip: [f32; 4],
    /// Corner radii of the clip (top-left, top-right, bottom-right, bottom-left).
    pub radii: [f32; 4],
    /// Bindless slot (low 24 bits) and sampler index (high 8 bits).
    pub texture: u32,
    /// `QUAD_*` flags.
    pub flags: u32,
    /// Alpha multiplier of the texture.
    pub alpha: f32,
    _pad: f32,
}

/// A pipeline registered with [`VulkanRenderer::create_pipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VulkanPipeline(usize);

impl VulkanPipeline {
    /// The built-in quad pipeline drawing [`Instance`]s.
    pub const QUAD: VulkanPipeline = VulkanPipeline(0);
}

#[derive(Debug)]
struct ShaderPair {
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    blend: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PushConstants {
    proj_x: [f32; 4],
    proj_y: [f32; 4],
    instances: u64,
    /// Address of the device's [`ColorTable`].
    colors: u64,
    /// Colour id of the image drawn into.
    target: u32,
}

/// Colour descriptions the device has seen, at most this many at once.
const MAX_COLORS: usize = 64;
/// Offset of the per-slot colour ids in the [`ColorTable`] buffer, after `MAX_COLORS²` transforms.
const SLOT_COLORS_OFFSET: usize = MAX_COLORS * MAX_COLORS * std::mem::size_of::<ColorTransform>();

/// The colour descriptions in use and the transforms between every pair, with the description of
/// every bindless slot, in one host-visible buffer the shaders read (`Colors` in the GLSL). Id 0 is
/// sRGB.
pub(super) struct ColorTable {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: NonNull<u8>,
    address: u64,
    /// Registered descriptions and the next id to recycle once all are taken.
    descriptions: Mutex<(Vec<ColorDescription>, usize)>,
}

// The mapping is only written under the lock or for a slot the writer owns.
unsafe impl Send for ColorTable {}
unsafe impl Sync for ColorTable {}

impl ColorTable {
    fn new(raw: &ash::Device, memory_properties: &vk::PhysicalDeviceMemoryProperties) -> Result<Self, VulkanError> {
        let size = SLOT_COLORS_OFFSET + MAX_TEXTURES as usize * 4;
        let buffer = unsafe {
            raw.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let memory_type = (0..memory_properties.memory_type_count)
            .find(|&i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory_properties.memory_types[i as usize].property_flags.contains(flags)
            })
            .ok_or(VulkanError::NoMemoryType)?;
        let mut allocate_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = unsafe {
            raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut allocate_flags),
                None,
            )
        }?;
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }?;
        let ptr = unsafe { raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        let address = unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let table = Self {
            buffer,
            memory,
            ptr: NonNull::new(ptr as *mut u8).unwrap(),
            address,
            descriptions: Mutex::new((Vec::new(), 1)),
        };
        table.id(&ColorDescription::SRGB);
        Ok(table)
    }

    fn write_transform(&self, src: usize, dst: usize, transform: ColorTransform) {
        unsafe {
            (self.ptr.as_ptr() as *mut ColorTransform)
                .add(src * MAX_COLORS + dst)
                .write(transform)
        };
    }

    /// The id of `description`, registering it and its transforms if it is new. When all ids are
    /// taken, the oldest registration after sRGB is replaced.
    fn id(&self, description: &ColorDescription) -> u32 {
        let mut guard = self.descriptions.lock().unwrap();
        let (descriptions, next) = &mut *guard;
        if let Some(id) = descriptions.iter().position(|d| d == description) {
            return id as u32;
        }
        let id = if descriptions.len() < MAX_COLORS {
            descriptions.push(*description);
            descriptions.len() - 1
        } else {
            let id = *next;
            *next = if id + 1 == MAX_COLORS { 1 } else { id + 1 };
            descriptions[id] = *description;
            id
        };
        for (other, existing) in descriptions.iter().enumerate() {
            self.write_transform(id, other, ColorTransform::new(description, existing));
            self.write_transform(other, id, ColorTransform::new(existing, description));
        }
        id as u32
    }

    fn transform(&self, src: u32, dst: u32) -> ColorTransform {
        let guard = self.descriptions.lock().unwrap();
        ColorTransform::new(&guard.0[src as usize], &guard.0[dst as usize])
    }

    fn set_slot(&self, slot: u32, id: u32) {
        unsafe {
            (self.ptr.as_ptr().add(SLOT_COLORS_OFFSET) as *mut u32)
                .add(slot as usize)
                .write(id)
        };
    }
}

pub(super) struct Bindless {
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    samplers: [vk::Sampler; 4],
    free: Arc<Mutex<(Vec<u32>, u32)>>,
}

/// An image's handles, destroyed on the reaper thread.
struct Reap {
    views: [Option<vk::ImageView>; 2],
    image: vk::Image,
    memory: Vec<vk::DeviceMemory>,
    slot: u32,
}

/// Destroys images off the render thread: freeing an imported dmabuf's memory took 0.5-0.9 ms
/// on M4 (a vkcube resize retires four swapchain images in one frame).
fn spawn_reaper(raw: ash::Device, free: Arc<Mutex<(Vec<u32>, u32)>>) -> (mpsc::Sender<Reap>, std::thread::JoinHandle<()>) {
    let (sender, receiver) = mpsc::channel::<Reap>();
    let thread = std::thread::Builder::new()
        .name("vulkan-reaper".into())
        .spawn(move || {
            for reap in receiver {
                unsafe {
                    for view in reap.views.into_iter().flatten() {
                        raw.destroy_image_view(view, None);
                    }
                    raw.destroy_image(reap.image, None);
                    for memory in reap.memory {
                        raw.free_memory(memory, None);
                    }
                }
                free.lock().unwrap().0.push(reap.slot);
            }
        })
        .expect("spawning the Vulkan reaper thread");
    (sender, thread)
}

pub(super) struct Device {
    phd: PhysicalDevice,
    raw: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    external_memory_fd: khr::external_memory_fd::Device,
    external_semaphore_fd: khr::external_semaphore_fd::Device,
    host_image_copy: ext::host_image_copy::Device,
    bindless: Bindless,
    colors: ColorTable,
    reaper: Mutex<Option<(mpsc::Sender<Reap>, std::thread::JoinHandle<()>)>>,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("phd", &self.phd)
            .field("queue_family", &self.queue_family)
            .finish_non_exhaustive()
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Some((sender, thread)) = self.reaper.get_mut().unwrap().take() {
            drop(sender);
            let _ = thread.join();
        }
        unsafe {
            let _ = self.raw.device_wait_idle();
            for sampler in self.bindless.samplers {
                self.raw.destroy_sampler(sampler, None);
            }
            self.raw.destroy_buffer(self.colors.buffer, None);
            self.raw.free_memory(self.colors.memory, None);
            self.raw.destroy_descriptor_pool(self.bindless.pool, None);
            self.raw.destroy_descriptor_set_layout(self.bindless.layout, None);
            self.raw.destroy_device(None);
        }
    }
}

impl Device {
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, VulkanError> {
        (0..self.memory_properties.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0
                    && self.memory_properties.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or(VulkanError::NoMemoryType)
    }

    fn allocate_slot(&self, view: vk::ImageView) -> u32 {
        let slot = {
            let mut free = self.bindless.free.lock().unwrap();
            match free.0.pop() {
                Some(slot) => slot,
                None => {
                    free.1 += 1;
                    assert!(free.1 <= MAX_TEXTURES, "bindless texture array exhausted");
                    free.1 - 1
                }
            }
        };
        let image_info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.bindless.set)
            .dst_binding(0)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info)];
        unsafe { self.raw.update_descriptor_sets(&write, &[]) };
        self.colors.set_slot(slot, 0);
        slot
    }
}

#[derive(Debug)]
enum ImageSource {
    Internal,
    Dmabuf,
}

pub(super) struct ImageInner {
    dev: Arc<Device>,
    image: vk::Image,
    memory: Vec<vk::DeviceMemory>,
    sample_view: vk::ImageView,
    attach_view: Option<vk::ImageView>,
    slot: u32,
    /// Colour id of the contents.
    color: AtomicU32,
    format: vk::Format,
    fourcc: Fourcc,
    size: Size<i32, BufferCoord>,
    has_alpha: bool,
    y_inverted: bool,
    source: ImageSource,
    /// Set once a dmabuf has been moved from `PREINITIALIZED` into `GENERAL`.
    initialized: AtomicBool,
    /// Timeline value of the last submission using the image.
    last_use: AtomicU64,
}

impl fmt::Debug for ImageInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageInner")
            .field("image", &self.image)
            .field("slot", &self.slot)
            .field("fourcc", &self.fourcc)
            .field("size", &self.size)
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl Drop for ImageInner {
    fn drop(&mut self) {
        let reap = Reap {
            views: [self.attach_view, Some(self.sample_view)],
            image: self.image,
            memory: std::mem::take(&mut self.memory),
            slot: self.slot,
        };
        let reaper = self.dev.reaper.lock().unwrap();
        reaper.as_ref().unwrap().0.send(reap).unwrap();
    }
}

impl ImageInner {
    fn is_foreign(&self) -> bool {
        matches!(self.source, ImageSource::Dmabuf)
    }
}

/// A texture of the [`VulkanRenderer`].
#[derive(Debug, Clone)]
pub struct VulkanTexture(pub(super) Arc<ImageInner>, Arc<()>);

impl VulkanTexture {
    fn new(image: Arc<ImageInner>) -> Self {
        Self(image, Arc::new(()))
    }

    /// Whether this is the only handle to the texture (references held by in-flight GPU work
    /// do not count: later work on the queue is ordered after them).
    pub fn is_unique_reference(&mut self) -> bool {
        Arc::strong_count(&self.1) == 1
    }

    /// Slot of the texture in the bindless array.
    pub fn slot(&self) -> u32 {
        self.0.slot
    }

    /// Whether the texture contains an alpha channel.
    pub fn has_alpha(&self) -> bool {
        self.0.has_alpha
    }

    /// Whether the texture is stored upside down.
    pub fn is_y_inverted(&self) -> bool {
        self.0.y_inverted
    }
}

impl PartialEq for VulkanTexture {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Texture for VulkanTexture {
    fn width(&self) -> u32 {
        self.0.size.w as u32
    }

    fn height(&self) -> u32 {
        self.0.size.h as u32
    }

    fn size(&self) -> Size<i32, BufferCoord> {
        self.0.size
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.0.fourcc)
    }
}

/// Render target of the [`VulkanRenderer`].
#[derive(Debug)]
pub struct VulkanTarget<'a> {
    pub(super) image: Arc<ImageInner>,
    pub(super) dmabuf: Option<&'a Dmabuf>,
}

impl Texture for VulkanTarget<'_> {
    fn width(&self) -> u32 {
        self.image.size.w as u32
    }

    fn height(&self) -> u32 {
        self.image.size.h as u32
    }

    fn size(&self) -> Size<i32, BufferCoord> {
        self.image.size
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.image.fourcc)
    }
}

/// The sync_file of a submission.
#[derive(Debug)]
pub struct VulkanFence {
    /// `None` when the driver reported the payload as already signaled.
    fd: Option<OwnedFd>,
}

impl VulkanFence {
    fn poll(&self, timeout: Option<&rustix::time::Timespec>) -> Result<bool, Interrupted> {
        let Some(fd) = self.fd.as_ref() else {
            return Ok(true);
        };
        let mut fds = [rustix::event::PollFd::new(fd, rustix::event::PollFlags::IN)];
        loop {
            match rustix::event::poll(&mut fds, timeout) {
                Ok(n) => return Ok(n > 0),
                Err(rustix::io::Errno::INTR) => continue,
                Err(_) => return Err(Interrupted),
            }
        }
    }
}

impl Fence for VulkanFence {
    fn is_signaled(&self) -> bool {
        self.poll(Some(&rustix::time::Timespec { tv_sec: 0, tv_nsec: 0 }))
            .unwrap_or(false)
    }

    fn wait(&self) -> Result<(), Interrupted> {
        self.poll(None).map(|_| ())
    }

    fn is_exportable(&self) -> bool {
        self.fd.is_some()
    }

    fn export(&self) -> Option<OwnedFd> {
        self.fd.as_ref().and_then(|fd| fd.try_clone().ok())
    }
}

/// Persistently mapped host buffer for instances.
#[derive(Debug)]
pub(super) struct HostBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: NonNull<u8>,
    address: u64,
    capacity: usize,
}

// The mapping is only written by the thread owning the renderer.
unsafe impl Send for HostBuffer {}

#[derive(Debug)]
struct Submission {
    value: u64,
    command_buffer: vk::CommandBuffer,
    wait_semaphores: Vec<vk::Semaphore>,
    export_semaphore: vk::Semaphore,
    /// Kept alive until the GPU is done with them.
    #[allow(dead_code)]
    images: Vec<Arc<ImageInner>>,
    buffer: Option<HostBuffer>,
    /// Readback and staging buffers, kept alive until the GPU is done with them.
    #[allow(dead_code)]
    buffers: Vec<Arc<Readback>>,
}

/// Uploads go through a staging arena and the GPU, not host image copies: those tile on the
/// CPU at about 0.6-1.6 GB/s (a 1220x1196 foot window took 10 ms on M4) and cost 10-45 us even
/// for a few hundred texels, where a memcpy into the arena runs at memory speed.
const STAGING_ARENA: usize = 4 << 20;
/// Free arenas kept for reuse.
const STAGING_KEEP: usize = 4;

/// A staging buffer copied into an image at the start of the next submission.
struct PendingUpload {
    image: Arc<ImageInner>,
    staging: Arc<Readback>,
    copy: vk::BufferImageCopy2<'static>,
}

impl fmt::Debug for PendingUpload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingUpload").field("image", &self.image).finish()
    }
}

#[derive(Debug, Default)]
struct DmabufFormats {
    texture: FormatSet,
    render: FormatSet,
    planes: HashMap<(vk::Format, u64), u32>,
}

/// Native Vulkan 1.4 renderer.
pub struct VulkanRenderer {
    dev: Arc<Device>,
    command_pool: vk::CommandPool,
    free_command_buffers: Vec<vk::CommandBuffer>,
    free_wait_semaphores: Vec<vk::Semaphore>,
    free_export_semaphores: Vec<vk::Semaphore>,
    free_buffers: Vec<HostBuffer>,
    pending_uploads: Vec<PendingUpload>,
    /// The arena uploads are copied into until the next submission, and its used bytes.
    staging: Option<(Arc<Readback>, usize)>,
    free_staging: Vec<Arc<Readback>>,
    timeline: vk::Semaphore,
    timeline_value: u64,
    submissions: VecDeque<Submission>,

    pipeline_layout: vk::PipelineLayout,
    shaders: Vec<ShaderPair>,
    pipelines: HashMap<(VulkanPipeline, vk::Format), vk::Pipeline>,

    downscale_filter: TextureFilter,
    upscale_filter: TextureFilter,
    debug_flags: DebugFlags,
    /// Colour id frames draw into instead of their target's, see [`Self::set_output_color`].
    output_color: Option<u32>,
    /// Scene frames compose in before their target is encoded, see [`Self::set_output_scene`].
    output_scene: Option<VulkanTexture>,

    dmabuf_formats: DmabufFormats,
    mem_formats: Vec<Fourcc>,
    dmabuf_textures: HashMap<WeakDmabuf, Arc<ImageInner>>,
    dmabuf_targets: HashMap<WeakDmabuf, Arc<ImageInner>>,

    /// Scratch storage reused by frames.
    scratch_instances: Vec<u8>,
    scratch_images: Vec<Arc<ImageInner>>,

    context_id: ContextId<VulkanTexture>,
    user_data: crate::utils::user_data::UserDataMap,
}

impl fmt::Debug for VulkanRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanRenderer")
            .field("dev", &self.dev)
            .field("timeline_value", &self.timeline_value)
            .field("submissions", &self.submissions.len())
            .finish_non_exhaustive()
    }
}

fn spirv(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

impl VulkanRenderer {
    /// The id of a colour description on this renderer's device. Id 0 is sRGB, the description
    /// of every texture until [`Self::set_texture_color`] changes it.
    pub fn color_id(&self, description: &ColorDescription) -> u32 {
        self.dev.colors.id(description)
    }

    /// Sets the colour description of a texture's contents, by [`Self::color_id`]. Drawing it
    /// converts from this to the description of the target; drawing into it converts to this.
    pub fn set_texture_color(&self, texture: &VulkanTexture, color: u32) {
        texture.0.color.store(color, Ordering::Relaxed);
        self.dev.colors.set_slot(texture.0.slot, color);
    }

    /// The colour id of a texture's contents.
    pub fn texture_color(&self, texture: &VulkanTexture) -> u32 {
        texture.0.color.load(Ordering::Relaxed)
    }

    /// Makes the following frames draw into the given colour description, whatever their target
    /// is; `None` returns to the target's own. Compositors set the output's description around
    /// the frames they scan out.
    pub fn set_output_color(&mut self, color: Option<u32>) {
        self.output_color = color;
    }

    /// Makes the following frames compose in `scene` and encode it into their target at the end:
    /// everything is drawn and blended in the scene's colour description (linear light for an
    /// HDR output), and one pass converts the scene to the output's colour. The scene must be
    /// renderable and of the target's size; it keeps the whole picture between frames, so the
    /// damage of a frame only has to cover what changed since the previous one.
    pub fn set_output_scene(&mut self, scene: Option<VulkanTexture>) {
        self.output_scene = scene;
    }

    /// The transform between two colour ids, for colours computed on the CPU.
    pub fn color_transform(&self, src: u32, dst: u32) -> ColorTransform {
        self.dev.colors.transform(src, dst)
    }

    /// Creates a renderer on the given physical device.
    pub fn new(phd: &PhysicalDevice) -> Result<Self, VulkanError> {
        if phd.api_version() < Version::VERSION_1_4 {
            return Err(VulkanError::ApiVersion(phd.api_version()));
        }
        for extension in REQUIRED_DEVICE_EXTENSIONS {
            if !phd.has_device_extension(extension) {
                return Err(VulkanError::MissingExtension(extension));
            }
        }

        let instance = phd.instance().handle();
        let queue_family = unsafe { instance.get_physical_device_queue_family_properties(phd.handle()) }
            .iter()
            .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or(VulkanError::NoGraphicsQueue)? as u32;

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let extensions = REQUIRED_DEVICE_EXTENSIONS
            .iter()
            .map(|name| name.as_ptr())
            .collect::<Vec<_>>();
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .descriptor_indexing(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_update_unused_while_pending(true)
            .shader_sampled_image_array_non_uniform_indexing(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut host_copy = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default().host_image_copy(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extensions)
            .push_next(&mut features12)
            .push_next(&mut features13)
            .push_next(&mut host_copy);
        let raw = unsafe { instance.create_device(phd.handle(), &device_info, None) }?;
        let queue = unsafe { raw.get_device_queue(queue_family, 0) };
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(phd.handle()) };

        let bindless = unsafe { create_bindless(&raw) }?;
        let reaper = spawn_reaper(raw.clone(), bindless.free.clone());
        let colors = ColorTable::new(&raw, &memory_properties)?;
        let dev = Arc::new(Device {
            phd: phd.clone(),
            external_memory_fd: khr::external_memory_fd::Device::new(instance, &raw),
            external_semaphore_fd: khr::external_semaphore_fd::Device::new(instance, &raw),
            host_image_copy: ext::host_image_copy::Device::new(instance, &raw),
            raw,
            queue,
            queue_family,
            memory_properties,
            reaper: Mutex::new(Some(reaper)),
            bindless,
            colors,
        });
        let raw = &dev.raw;

        let command_pool = unsafe {
            raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }?;
        let mut timeline_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = unsafe {
            raw.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type), None)
        }?;

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<PushConstants>() as u32)];
        let set_layouts = [dev.bindless.layout];
        let pipeline_layout = unsafe {
            raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }?;
        let module = |code: &[u8]| unsafe {
            raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv(code)), None)
        };
        let quad = ShaderPair {
            vertex: module(include_bytes!(concat!(env!("OUT_DIR"), "/quad.vert.spv")))?,
            fragment: module(include_bytes!(concat!(env!("OUT_DIR"), "/quad.frag.spv")))?,
            blend: true,
        };

        let dmabuf_formats = query_dmabuf_formats(&dev);
        let mem_formats = FORMATS
            .iter()
            .filter(|(_, format, ..)| supports_host_transfer(&dev, *format))
            .map(|(code, ..)| *code)
            .collect::<Vec<_>>();
        info!(
            device = phd.name(),
            texture_formats = dmabuf_formats.texture.iter().count(),
            render_formats = dmabuf_formats.render.iter().count(),
            memory_formats = mem_formats.len(),
            "Vulkan renderer initialized"
        );

        Ok(VulkanRenderer {
            dev,
            command_pool,
            free_command_buffers: Vec::new(),
            free_wait_semaphores: Vec::new(),
            free_export_semaphores: Vec::new(),
            free_buffers: Vec::new(),
            pending_uploads: Vec::new(),
            staging: None,
            free_staging: Vec::new(),
            timeline,
            timeline_value: 0,
            submissions: VecDeque::new(),
            pipeline_layout,
            shaders: vec![quad],
            pipelines: HashMap::new(),
            downscale_filter: TextureFilter::Linear,
            upscale_filter: TextureFilter::Linear,
            debug_flags: DebugFlags::empty(),
            output_color: None,
            output_scene: None,
            dmabuf_formats,
            mem_formats,
            dmabuf_textures: HashMap::new(),
            dmabuf_targets: HashMap::new(),
            scratch_instances: Vec::new(),
            scratch_images: Vec::new(),
            context_id: ContextId::new(),
            user_data: crate::utils::user_data::UserDataMap::new(),
        })
    }

    /// Whether the device was lost (checked after a failed submission).
    pub fn is_device_lost(&self) -> bool {
        let result = unsafe { self.dev.raw.device_wait_idle() };
        result == Err(vk::Result::ERROR_DEVICE_LOST)
    }

    /// Data attached to this renderer by its user.
    pub fn user_data(&self) -> &crate::utils::user_data::UserDataMap {
        &self.user_data
    }

    /// The physical device of the renderer.
    pub fn physical_device(&self) -> &PhysicalDevice {
        &self.dev.phd
    }

    /// The logical device of the renderer.
    pub fn device(&self) -> &ash::Device {
        &self.dev.raw
    }

    /// Registers a pipeline built from SPIR-V words.
    ///
    /// Shaders share the renderer's interface: descriptor set 0 is the bindless texture array
    /// (binding 0) with its samplers (binding 1), and the push constants are two projection rows
    /// (`vec4 proj_x, proj_y`) followed by the address of the instance array of the draw. Each
    /// quad is a 4-vertex triangle strip indexed by `gl_InstanceIndex` into that array.
    pub fn create_pipeline(
        &mut self,
        vertex: &[u32],
        fragment: &[u32],
        blend: bool,
    ) -> Result<VulkanPipeline, VulkanError> {
        let module = |code: &[u32]| unsafe {
            self.dev
                .raw
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
        };
        let pair = ShaderPair {
            vertex: module(vertex)?,
            fragment: module(fragment)?,
            blend,
        };
        self.shaders.push(pair);
        Ok(VulkanPipeline(self.shaders.len() - 1))
    }

    pub(super) fn pipeline(&mut self, id: VulkanPipeline, format: vk::Format) -> Result<vk::Pipeline, VulkanError> {
        if let Some(pipeline) = self.pipelines.get(&(id, format)) {
            return Ok(*pipeline);
        }
        let shader = &self.shaders[id.0];
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(shader.vertex)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(shader.fragment)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Premultiplied blending everywhere: on the tile-based GPU blending happens in tile memory.
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(shader.blend)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let formats = [format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        let pipeline = unsafe {
            self.dev
                .raw
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .map_err(|(_, err)| err)?[0];
        self.pipelines.insert((id, format), pipeline);
        Ok(pipeline)
    }

    /// Sampler index for the current filters, in the high byte of `Instance.texture`.
    pub(super) fn sampler_bits(&self) -> u32 {
        let index = |filter: TextureFilter| match filter {
            TextureFilter::Nearest => 0,
            TextureFilter::Linear => 1,
        };
        (index(self.downscale_filter) * 2 + index(self.upscale_filter)) << 24
    }

    fn command_buffer(&mut self) -> Result<vk::CommandBuffer, VulkanError> {
        let command_buffer = match self.free_command_buffers.pop() {
            Some(command_buffer) => command_buffer,
            None => unsafe {
                self.dev.raw.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0],
        };
        unsafe {
            self.dev.raw.begin_command_buffer(
                command_buffer,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }?;
        Ok(command_buffer)
    }

    /// A mapped instance buffer holding at least `len` instances.
    fn host_buffer(&mut self, bytes: usize) -> Result<HostBuffer, VulkanError> {
        if let Some(index) = self.free_buffers.iter().position(|buffer| buffer.capacity >= bytes) {
            return Ok(self.free_buffers.swap_remove(index));
        }
        let capacity = bytes.next_power_of_two().max(64 * 1024);
        let raw = &self.dev.raw;
        let buffer = unsafe {
            raw.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(capacity as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let memory_type = self.dev.memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = unsafe {
            raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut flags),
                None,
            )
        }?;
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }?;
        let ptr = unsafe { raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        let address =
            unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(HostBuffer {
            buffer,
            memory,
            ptr: NonNull::new(ptr as *mut u8).unwrap(),
            address,
            capacity,
        })
    }

    /// Drops the resources of completed submissions.
    fn retire(&mut self) -> Result<(), VulkanError> {
        let completed = unsafe { self.dev.raw.get_semaphore_counter_value(self.timeline) }?;
        while self.submissions.front().is_some_and(|s| s.value <= completed) {
            let submission = self.submissions.pop_front().unwrap();
            unsafe {
                self.dev
                    .raw
                    .reset_command_buffer(submission.command_buffer, vk::CommandBufferResetFlags::empty())
            }?;
            self.free_command_buffers.push(submission.command_buffer);
            self.free_wait_semaphores.extend(submission.wait_semaphores);
            self.free_export_semaphores.push(submission.export_semaphore);
            self.free_buffers.extend(submission.buffer);
            for buffer in submission.buffers {
                if buffer.staging && self.free_staging.len() < STAGING_KEEP && Arc::strong_count(&buffer) == 1 {
                    self.free_staging.push(buffer);
                }
            }
        }
        self.dmabuf_textures.retain(|weak, _| !weak.is_gone());
        self.dmabuf_targets.retain(|weak, _| !weak.is_gone());
        Ok(())
    }

    /// Orders the command buffer after previous submissions and acquires the foreign images.
    fn record_acquire(&self, command_buffer: vk::CommandBuffer, images: &[Arc<ImageInner>]) {
        let memory_barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let image_barriers = images
            .iter()
            .filter(|image| image.is_foreign())
            .map(|image| {
                let old_layout = if image.initialized.swap(true, Ordering::AcqRel) {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::PREINITIALIZED
                };
                vk::ImageMemoryBarrier2::default()
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                    .dst_queue_family_index(self.dev.queue_family)
                    .image(image.image)
                    .subresource_range(COLOR_RANGE)
            })
            .collect::<Vec<_>>();
        unsafe {
            self.dev.raw.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default()
                    .memory_barriers(&memory_barriers)
                    .image_memory_barriers(&image_barriers),
            )
        };
    }

    /// Releases the foreign images back to `VK_QUEUE_FAMILY_FOREIGN_EXT`.
    fn record_release(&self, command_buffer: vk::CommandBuffer, images: &[Arc<ImageInner>]) {
        let image_barriers = images
            .iter()
            .filter(|image| image.is_foreign())
            .map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(self.dev.queue_family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                    .image(image.image)
                    .subresource_range(COLOR_RANGE)
            })
            .collect::<Vec<_>>();
        if image_barriers.is_empty() {
            return;
        }
        unsafe {
            self.dev.raw.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&image_barriers),
            )
        };
    }

    /// Submits a command buffer that already contains its acquire and release barriers.
    fn submit(
        &mut self,
        command_buffer: vk::CommandBuffer,
        images: Vec<Arc<ImageInner>>,
        waits: Vec<OwnedFd>,
        buffer: Option<HostBuffer>,
        buffers: Vec<Arc<Readback>>,
    ) -> Result<VulkanFence, VulkanError> {
        let mut wait_semaphores = Vec::with_capacity(waits.len());
        let mut wait_infos = Vec::with_capacity(waits.len());
        for fd in waits {
            let semaphore = match self.free_wait_semaphores.pop() {
                Some(semaphore) => semaphore,
                None => unsafe { self.dev.raw.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?,
            };
            unsafe {
                self.dev.external_semaphore_fd.import_semaphore_fd(
                    &vk::ImportSemaphoreFdInfoKHR::default()
                        .semaphore(semaphore)
                        .flags(vk::SemaphoreImportFlags::TEMPORARY)
                        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                        .fd(fd.as_raw_fd()),
                )
            }?;
            // The driver owns the fd after a successful import.
            std::mem::forget(fd);
            wait_semaphores.push(semaphore);
            wait_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let export_semaphore = match self.free_export_semaphores.pop() {
            Some(semaphore) => semaphore,
            None => {
                let mut export =
                    vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                unsafe {
                    self.dev
                        .raw
                        .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut export), None)
                }?
            }
        };

        self.timeline_value += 1;
        let value = self.timeline_value;
        let command_buffer_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let signal_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(export_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&command_buffer_infos)
            .signal_semaphore_infos(&signal_infos);
        unsafe { self.dev.raw.queue_submit2(self.dev.queue, &[submit], vk::Fence::null()) }?;

        // Exporting a sync_file resets the binary semaphore, so it can be reused once retired.
        let fd = unsafe {
            self.dev.external_semaphore_fd.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(export_semaphore)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD),
            )
        }?;
        let fence = VulkanFence {
            fd: (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) }),
        };

        for image in &images {
            image.last_use.store(value, Ordering::Release);
        }
        self.submissions.push_back(Submission {
            value,
            command_buffer,
            wait_semaphores,
            export_semaphore,
            images,
            buffer,
            buffers,
        });
        Ok(fence)
    }

    fn create_image(
        &self,
        fourcc: Fourcc,
        size: Size<i32, BufferCoord>,
        usage: vk::ImageUsageFlags,
    ) -> Result<Arc<ImageInner>, VulkanError> {
        let (format, opaque, _) = format_info(fourcc)?;
        let raw = &self.dev.raw;
        let usage = usage
            | vk::ImageUsageFlags::HOST_TRANSFER_EXT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST;
        let image = unsafe {
            raw.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: size.w as u32,
                        height: size.h as u32,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let requirements = unsafe { raw.get_image_memory_requirements(image) };
        let memory_type = self
            .dev
            .memory_type(requirements.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let memory = unsafe {
            raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut dedicated),
                None,
            )
        }?;
        unsafe { raw.bind_image_memory(image, memory, 0) }?;
        let transition = [vk::HostImageLayoutTransitionInfoEXT::default()
            .image(image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .subresource_range(COLOR_RANGE)];
        unsafe { self.dev.host_image_copy.transition_image_layout(&transition) }?;
        self.wrap_image(
            image,
            vec![memory],
            format,
            fourcc,
            opaque,
            size,
            false,
            usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            ImageSource::Internal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn wrap_image(
        &self,
        image: vk::Image,
        memory: Vec<vk::DeviceMemory>,
        format: vk::Format,
        fourcc: Fourcc,
        opaque: bool,
        size: Size<i32, BufferCoord>,
        y_inverted: bool,
        renderable: bool,
        source: ImageSource,
    ) -> Result<Arc<ImageInner>, VulkanError> {
        let raw = &self.dev.raw;
        let view = |components: vk::ComponentMapping| unsafe {
            raw.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .components(components)
                    .subresource_range(COLOR_RANGE),
                None,
            )
        };
        let sample_view = view(vk::ComponentMapping {
            a: if opaque {
                vk::ComponentSwizzle::ONE
            } else {
                vk::ComponentSwizzle::IDENTITY
            },
            ..Default::default()
        })?;
        let attach_view = renderable.then(|| view(vk::ComponentMapping::default())).transpose()?;
        let slot = self.dev.allocate_slot(sample_view);
        Ok(Arc::new(ImageInner {
            dev: self.dev.clone(),
            image,
            memory,
            sample_view,
            attach_view,
            slot,
            color: AtomicU32::new(0),
            format,
            fourcc,
            size,
            has_alpha: !opaque && has_alpha(fourcc),
            y_inverted,
            initialized: AtomicBool::new(matches!(source, ImageSource::Internal)),
            source,
            last_use: AtomicU64::new(0),
        }))
    }

    fn import_dmabuf_image(&self, dmabuf: &Dmabuf, render: bool) -> Result<Arc<ImageInner>, VulkanError> {
        let format = dmabuf.format();
        let (vk_format, opaque, _) = format_info(format.code)?;
        let supported = if render {
            &self.dmabuf_formats.render
        } else {
            &self.dmabuf_formats.texture
        };
        if !supported.contains(&format) {
            return Err(VulkanError::UnsupportedDmabufFormat(format));
        }
        let modifier: u64 = format.modifier.into();
        let planes = self.dmabuf_formats.planes[&(vk_format, modifier)];
        if dmabuf.num_planes() != planes as usize {
            return Err(VulkanError::PlaneCount {
                planes: dmabuf.num_planes(),
                expected: planes,
            });
        }

        let fds = dmabuf.handles().collect::<Vec<_>>();
        let disjoint = !fds.windows(2).all(|pair| same_file(pair[0], pair[1]));
        let layouts = dmabuf
            .offsets()
            .zip(dmabuf.strides())
            .map(|(offset, stride)| vk::SubresourceLayout {
                offset: offset as u64,
                size: 0,
                row_pitch: stride as u64,
                array_pitch: 0,
                depth_pitch: 0,
            })
            .collect::<Vec<_>>();
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&layouts);
        let mut external =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let usage = if render {
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED
        } else {
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC
        };
        let size = dmabuf.size();
        let raw = &self.dev.raw;
        let image = unsafe {
            raw.create_image(
                &vk::ImageCreateInfo::default()
                    .flags(if disjoint {
                        vk::ImageCreateFlags::DISJOINT
                    } else {
                        vk::ImageCreateFlags::empty()
                    })
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk_format)
                    .extent(vk::Extent3D {
                        width: size.w as u32,
                        height: size.h as u32,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::PREINITIALIZED)
                    .push_next(&mut explicit)
                    .push_next(&mut external),
                None,
            )
        }?;

        let bind_count = if disjoint { fds.len() } else { 1 };
        let aspects = [
            vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
        ];
        let mut memory = Vec::with_capacity(bind_count);
        let result = (|| {
            for (plane, fd) in fds.iter().take(bind_count).enumerate() {
                let mut fd_properties = vk::MemoryFdPropertiesKHR::default();
                unsafe {
                    self.dev.external_memory_fd.get_memory_fd_properties(
                        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                        fd.as_raw_fd(),
                        &mut fd_properties,
                    )
                }?;
                let mut plane_info = vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspects[plane]);
                let mut requirements_info = vk::ImageMemoryRequirementsInfo2::default().image(image);
                if disjoint {
                    requirements_info = requirements_info.push_next(&mut plane_info);
                }
                let mut requirements = vk::MemoryRequirements2::default();
                unsafe { raw.get_image_memory_requirements2(&requirements_info, &mut requirements) };
                let memory_type = self.dev.memory_type(
                    requirements.memory_requirements.memory_type_bits & fd_properties.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )?;
                let owned = fd.try_clone_to_owned()?;
                let mut import = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                    .fd(owned.as_raw_fd());
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let mut allocate = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.memory_requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut import);
                if !disjoint {
                    allocate = allocate.push_next(&mut dedicated);
                }
                let allocated = unsafe { raw.allocate_memory(&allocate, None) }?;
                // The driver owns the fd after a successful import.
                std::mem::forget(owned);
                memory.push(allocated);
            }
            let mut plane_binds = aspects[..bind_count]
                .iter()
                .map(|aspect| vk::BindImagePlaneMemoryInfo::default().plane_aspect(*aspect))
                .collect::<Vec<_>>();
            let binds = plane_binds
                .iter_mut()
                .zip(&memory)
                .map(|(plane_bind, memory)| {
                    let bind = vk::BindImageMemoryInfo::default().image(image).memory(*memory);
                    if disjoint {
                        bind.push_next(plane_bind)
                    } else {
                        bind
                    }
                })
                .collect::<Vec<_>>();
            unsafe { raw.bind_image_memory2(&binds) }?;
            Ok::<_, VulkanError>(())
        })();
        if let Err(err) = result {
            unsafe {
                raw.destroy_image(image, None);
                for allocated in memory {
                    raw.free_memory(allocated, None);
                }
            }
            return Err(err);
        }

        self.wrap_image(
            image,
            memory,
            vk_format,
            format.code,
            opaque,
            size,
            dmabuf.y_inverted(),
            render,
            ImageSource::Dmabuf,
        )
    }

    /// Copies `region` of `image` into host memory, converting to `fourcc` with a blit when needed.
    fn read_image(
        &mut self,
        image: &Arc<ImageInner>,
        region: Rectangle<i32, BufferCoord>,
        fourcc: Fourcc,
    ) -> Result<VulkanMapping, VulkanError> {
        let (format, _, bpp) = format_info(fourcc)?;
        let len = (region.size.w * region.size.h) as u64 * bpp as u64;
        let raw = self.dev.raw.clone();
        let buffer = unsafe {
            raw.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(len)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let memory_type = self.dev.memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let memory = unsafe {
            raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            )
        }?;
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }?;
        let ptr = unsafe { raw.map_memory(memory, 0, len, vk::MemoryMapFlags::empty()) }? as *const u8;
        let readback = Arc::new(Readback {
            dev: self.dev.clone(),
            buffer,
            memory,
            ptr,
            len: len as usize,
            staging: false,
        });

        let mut images = vec![image.clone()];
        let (source, offset) = if format == image.format {
            (image.image, region.loc)
        } else {
            let converted = self.create_image(fourcc, region.size, vk::ImageUsageFlags::TRANSFER_DST)?;
            images.push(converted);
            (images[1].image, (0, 0).into())
        };
        let command_buffer = self.command_buffer()?;
        self.record_acquire(command_buffer, &images);
        let mut buffers = vec![readback.clone()];
        self.record_uploads(command_buffer, &mut images, &mut buffers);
        unsafe {
            if source != image.image {
                let regions = [vk::ImageBlit2::default()
                    .src_subresource(COLOR_LAYERS)
                    .src_offsets([
                        vk::Offset3D {
                            x: region.loc.x,
                            y: region.loc.y,
                            z: 0,
                        },
                        vk::Offset3D {
                            x: region.loc.x + region.size.w,
                            y: region.loc.y + region.size.h,
                            z: 1,
                        },
                    ])
                    .dst_subresource(COLOR_LAYERS)
                    .dst_offsets([
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: region.size.w,
                            y: region.size.h,
                            z: 1,
                        },
                    ])];
                raw.cmd_blit_image2(
                    command_buffer,
                    &vk::BlitImageInfo2::default()
                        .src_image(image.image)
                        .src_image_layout(vk::ImageLayout::GENERAL)
                        .dst_image(source)
                        .dst_image_layout(vk::ImageLayout::GENERAL)
                        .regions(&regions)
                        .filter(vk::Filter::NEAREST),
                );
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::BLIT)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                raw.cmd_pipeline_barrier2(command_buffer, &vk::DependencyInfo::default().memory_barriers(&barrier));
            }
            let copies = [vk::BufferImageCopy2::default()
                .buffer_row_length(region.size.w as u32)
                .buffer_image_height(region.size.h as u32)
                .image_subresource(COLOR_LAYERS)
                .image_offset(vk::Offset3D {
                    x: offset.x,
                    y: offset.y,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: region.size.w as u32,
                    height: region.size.h as u32,
                    depth: 1,
                })];
            raw.cmd_copy_image_to_buffer2(
                command_buffer,
                &vk::CopyImageToBufferInfo2::default()
                    .src_image(source)
                    .src_image_layout(vk::ImageLayout::GENERAL)
                    .dst_buffer(buffer)
                    .regions(&copies),
            );
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            raw.cmd_pipeline_barrier2(command_buffer, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        self.record_release(command_buffer, &images);
        unsafe { raw.end_command_buffer(command_buffer) }?;
        let fence = self.submit(command_buffer, images, Vec::new(), None, buffers)?;
        let _ = self.retire();
        Ok(VulkanMapping {
            readback,
            value: self.timeline_value,
            timeline: self.timeline,
            fence,
            size: region.size,
            fourcc,
        })
    }

    /// Host copy of `region` from `data` (rows of `row_length` texels) into `image`.
    fn upload(
        &mut self,
        image: &Arc<ImageInner>,
        data: *const u8,
        row_length: u32,
        region: Rectangle<i32, BufferCoord>,
    ) -> Result<(), VulkanError> {
        let (_, _, bpp) = format_info(image.fourcc)?;
        let bpp = bpp as usize;
        let offset = (region.loc.y as usize * row_length as usize + region.loc.x as usize) * bpp;
        let row = region.size.w as usize * bpp;
        let (staging, at) = self.staging_alloc(row * region.size.h as usize)?;
        for y in 0..region.size.h as usize {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.add(offset + y * row_length as usize * bpp),
                    (staging.ptr as *mut u8).add(at + y * row),
                    row,
                )
            };
        }
        self.pending_uploads.push(PendingUpload {
            image: image.clone(),
            staging,
            copy: vk::BufferImageCopy2::default()
                .buffer_offset(at as u64)
                .image_subresource(COLOR_LAYERS)
                .image_offset(vk::Offset3D {
                    x: region.loc.x,
                    y: region.loc.y,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: region.size.w as u32,
                    height: region.size.h as u32,
                    depth: 1,
                }),
        });
        Ok(())
    }

    /// `len` bytes in the current staging arena, 16-aligned: in a new or reused arena when the
    /// current one is full.
    fn staging_alloc(&mut self, len: usize) -> Result<(Arc<Readback>, usize), VulkanError> {
        if let Some((arena, used)) = self.staging.as_mut() {
            let at = used.next_multiple_of(16);
            if at + len <= arena.len {
                *used = at + len;
                return Ok((arena.clone(), at));
            }
        }
        let arena = match self.free_staging.iter().position(|arena| arena.len >= len) {
            Some(index) => self.free_staging.swap_remove(index),
            None => self.staging_buffer(len.max(STAGING_ARENA))?,
        };
        self.staging = Some((arena.clone(), len));
        Ok((arena, 0))
    }

    /// A mapped host buffer to copy from.
    fn staging_buffer(&self, len: usize) -> Result<Arc<Readback>, VulkanError> {
        let raw = &self.dev.raw;
        let buffer = unsafe {
            raw.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(len as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let memory_type = self.dev.memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let memory = unsafe {
            raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            )
        }?;
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }?;
        let ptr = unsafe { raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }? as *const u8;
        Ok(Arc::new(Readback {
            dev: self.dev.clone(),
            buffer,
            memory,
            ptr,
            len,
            staging: true,
        }))
    }

    /// Records the pending staging copies at the start of a submission, ordered after the
    /// GPU's earlier use of their images by the submission order and the acquire barrier, and
    /// before this submission's use by a barrier.
    pub(super) fn record_uploads(
        &mut self,
        command_buffer: vk::CommandBuffer,
        images: &mut Vec<Arc<ImageInner>>,
        buffers: &mut Vec<Arc<Readback>>,
    ) {
        if self.pending_uploads.is_empty() {
            return;
        }
        let raw = &self.dev.raw;
        for upload in self.pending_uploads.drain(..) {
            let regions = [upload.copy];
            unsafe {
                raw.cmd_copy_buffer_to_image2(
                    command_buffer,
                    &vk::CopyBufferToImageInfo2::default()
                        .src_buffer(upload.staging.buffer)
                        .dst_image(upload.image.image)
                        .dst_image_layout(vk::ImageLayout::GENERAL)
                        .regions(&regions),
                )
            };
            images.push(upload.image);
            if !buffers.iter().any(|b| Arc::ptr_eq(b, &upload.staging)) {
                buffers.push(upload.staging);
            }
        }
        self.staging = None;
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { raw.cmd_pipeline_barrier2(command_buffer, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.raw.device_wait_idle();
        }
        let _ = self.retire();
        let raw = &self.dev.raw;
        unsafe {
            for pipeline in self.pipelines.values() {
                raw.destroy_pipeline(*pipeline, None);
            }
            for shader in &self.shaders {
                raw.destroy_shader_module(shader.vertex, None);
                raw.destroy_shader_module(shader.fragment, None);
            }
            raw.destroy_pipeline_layout(self.pipeline_layout, None);
            for semaphore in self.free_wait_semaphores.drain(..).chain(self.free_export_semaphores.drain(..)) {
                raw.destroy_semaphore(semaphore, None);
            }
            for buffer in self.free_buffers.drain(..) {
                raw.destroy_buffer(buffer.buffer, None);
                raw.free_memory(buffer.memory, None);
            }
            raw.destroy_semaphore(self.timeline, None);
            raw.destroy_command_pool(self.command_pool, None);
        }
    }
}

unsafe fn create_bindless(raw: &ash::Device) -> Result<Bindless, VulkanError> {
    let filters = [vk::Filter::NEAREST, vk::Filter::LINEAR];
    let mut samplers = [vk::Sampler::null(); 4];
    for (min, min_filter) in filters.iter().enumerate() {
        for (mag, mag_filter) in filters.iter().enumerate() {
            samplers[min * 2 + mag] = unsafe {
                raw.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .min_filter(*min_filter)
                        .mag_filter(*mag_filter)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
            }?;
        }
    }
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(MAX_TEXTURES)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(4)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&samplers),
    ];
    let binding_flags = [
        vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
        vk::DescriptorBindingFlags::empty(),
    ];
    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let layout = unsafe {
        raw.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut flags_info),
            None,
        )
    }?;
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: MAX_TEXTURES,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: 4,
        },
    ];
    let pool = unsafe {
        raw.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )
    }?;
    let layouts = [layout];
    let set = unsafe {
        raw.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
    }?[0];
    Ok(Bindless {
        pool,
        layout,
        set,
        samplers,
        free: Arc::new(Mutex::new((Vec::new(), 0))),
    })
}

fn same_file(a: BorrowedFd<'_>, b: BorrowedFd<'_>) -> bool {
    match (rustix::fs::fstat(a), rustix::fs::fstat(b)) {
        (Ok(a), Ok(b)) => a.st_dev == b.st_dev && a.st_ino == b.st_ino,
        _ => false,
    }
}

fn supports_host_transfer(dev: &Device, format: vk::Format) -> bool {
    let mut properties3 = vk::FormatProperties3::default();
    let mut properties = vk::FormatProperties2::default().push_next(&mut properties3);
    unsafe { dev.phd.get_format_properties(format, &mut properties) };
    properties3.optimal_tiling_features.contains(
        vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT
            | vk::FormatFeatureFlags2::SAMPLED_IMAGE
            | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR,
    )
}

fn query_dmabuf_formats(dev: &Device) -> DmabufFormats {
    let instance = dev.phd.instance().handle();
    let mut formats = DmabufFormats::default();
    let mut texture = Vec::new();
    let mut render = Vec::new();
    for &(fourcc, format, ..) in FORMATS {
        let Ok(modifiers) = dev.phd.get_format_modifier_properties(format) else {
            continue;
        };
        for properties in modifiers {
            let modifier = properties.drm_format_modifier;
            let features = properties.drm_format_modifier_tiling_features;
            let importable = |usage: vk::ImageUsageFlags| {
                let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
                    .drm_format_modifier(modifier)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                let info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(format)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .usage(usage)
                    .push_next(&mut modifier_info)
                    .push_next(&mut external_info);
                let mut external_properties = vk::ExternalImageFormatProperties::default();
                let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external_properties);
                let result = unsafe {
                    instance.get_physical_device_image_format_properties2(dev.phd.handle(), &info, &mut properties)
                };
                result.is_ok()
                    && external_properties
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            };
            let drm_format = DrmFormat {
                code: fourcc,
                modifier: Modifier::from(modifier),
            };
            let mut known = false;
            if features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                && importable(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC)
            {
                texture.push(drm_format);
                known = true;
            }
            if features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
                && importable(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED,
                )
            {
                render.push(drm_format);
                known = true;
            }
            if known {
                formats
                    .planes
                    .insert((format, modifier), properties.drm_format_modifier_plane_count);
            }
        }
    }
    debug!(?texture, ?render, "dmabuf formats");
    formats.texture = texture.into_iter().collect();
    formats.render = render.into_iter().collect();
    formats
}

/// A host-visible buffer a readback copies into, mapped for its lifetime.
#[derive(Debug)]
pub(super) struct Readback {
    dev: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *const u8,
    len: usize,
    /// A staging arena, reused once its submissions retire.
    staging: bool,
}

// The mapping is only read after the GPU signals the copy done.
unsafe impl Send for Readback {}
unsafe impl Sync for Readback {}

impl Drop for Readback {
    fn drop(&mut self) {
        unsafe {
            self.dev.raw.unmap_memory(self.memory);
            self.dev.raw.destroy_buffer(self.buffer, None);
            self.dev.raw.free_memory(self.memory, None);
        }
    }
}

/// Host copy of an image region, see [`ExportMem`]: the copy is submitted, not waited for.
/// [`VulkanMapping::fence`] signals when it is done, and mapping it waits only until then, so
/// a caller can poll the fence in its event loop and map without blocking.
#[derive(Debug)]
pub struct VulkanMapping {
    readback: Arc<Readback>,
    value: u64,
    timeline: vk::Semaphore,
    fence: VulkanFence,
    size: Size<i32, BufferCoord>,
    fourcc: Fourcc,
}

impl VulkanMapping {
    /// The sync_file of the copy; None if it was already done when submitted.
    pub fn fence(&self) -> Option<OwnedFd> {
        self.fence.export()
    }

    /// Whether the copy is done, without waiting.
    pub fn is_ready(&self) -> bool {
        self.fence.is_signaled()
    }

    /// The copied bytes, waiting for the copy if it is not done.
    pub fn bytes(&self) -> Result<&[u8], VulkanError> {
        let dev = &self.readback.dev;
        let semaphores = [self.timeline];
        let values = [self.value];
        unsafe {
            dev.raw.wait_semaphores(
                &vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values),
                u64::MAX,
            )?;
            let range = [vk::MappedMemoryRange::default()
                .memory(self.readback.memory)
                .size(vk::WHOLE_SIZE)];
            dev.raw.invalidate_mapped_memory_ranges(&range)?;
            Ok(std::slice::from_raw_parts(self.readback.ptr, self.readback.len))
        }
    }
}

impl Texture for VulkanMapping {
    fn width(&self) -> u32 {
        self.size.w as u32
    }

    fn height(&self) -> u32 {
        self.size.h as u32
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.fourcc)
    }
}

impl TextureMapping for VulkanMapping {
    fn flipped(&self) -> bool {
        false
    }
}

impl RendererSuper for VulkanRenderer {
    type Error = VulkanError;
    type TextureId = VulkanTexture;
    type Framebuffer<'buffer> = VulkanTarget<'buffer>;
    type Frame<'frame, 'buffer>
        = VulkanFrame<'frame, 'buffer>
    where
        'buffer: 'frame;
}

impl Renderer for VulkanRenderer {
    fn context_id(&self) -> ContextId<VulkanTexture> {
        self.context_id.clone()
    }

    fn downscale_filter(&mut self, filter: TextureFilter) -> Result<(), VulkanError> {
        self.downscale_filter = filter;
        Ok(())
    }

    fn upscale_filter(&mut self, filter: TextureFilter) -> Result<(), VulkanError> {
        self.upscale_filter = filter;
        Ok(())
    }

    fn set_debug_flags(&mut self, flags: DebugFlags) {
        self.debug_flags = flags;
    }

    fn debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    fn render<'frame, 'buffer>(
        &'frame mut self,
        target: &'frame mut VulkanTarget<'buffer>,
        output_size: Size<i32, crate::utils::Physical>,
        dst_transform: crate::utils::Transform,
    ) -> Result<VulkanFrame<'frame, 'buffer>, VulkanError>
    where
        'buffer: 'frame,
    {
        self.retire()?;
        VulkanFrame::new(self, target, output_size, dst_transform)
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), VulkanError> {
        sync.wait().map_err(|_| VulkanError::SyncInterrupted)
    }

    fn cleanup_texture_cache(&mut self) -> Result<(), VulkanError> {
        self.retire()
    }
}

impl ImportMem for VulkanRenderer {
    fn import_memory(
        &mut self,
        data: &[u8],
        format: Fourcc,
        size: Size<i32, BufferCoord>,
        flipped: bool,
    ) -> Result<VulkanTexture, VulkanError> {
        let (_, _, bpp) = format_info(format)?;
        let expected = (size.w * size.h) as usize * bpp as usize;
        if data.len() < expected {
            return Err(VulkanError::IncompleteBuffer {
                expected,
                actual: data.len(),
            });
        }
        let mut image = self.create_image(format, size, vk::ImageUsageFlags::TRANSFER_SRC)?;
        Arc::get_mut(&mut image).unwrap().y_inverted = flipped;
        self.upload(&image, data.as_ptr(), size.w as u32, Rectangle::from_size(size))?;
        Ok(VulkanTexture::new(image))
    }

    fn update_memory(
        &mut self,
        texture: &VulkanTexture,
        data: &[u8],
        region: Rectangle<i32, BufferCoord>,
    ) -> Result<(), VulkanError> {
        if texture.0.is_foreign() {
            return Err(VulkanError::NotUpdatable);
        }
        let (_, _, bpp) = format_info(texture.0.fourcc)?;
        let expected = (texture.0.size.w * texture.0.size.h) as usize * bpp as usize;
        if data.len() < expected {
            return Err(VulkanError::IncompleteBuffer {
                expected,
                actual: data.len(),
            });
        }
        self.upload(&texture.0, data.as_ptr(), texture.0.size.w as u32, region)
    }

    fn mem_formats(&self) -> Box<dyn Iterator<Item = Fourcc>> {
        Box::new(self.mem_formats.clone().into_iter())
    }
}

#[cfg(feature = "wayland_frontend")]
impl VulkanRenderer {
    fn import_shm_untagged(
        &mut self,
        buffer: &wl_buffer::WlBuffer,
        surface: Option<&SurfaceData>,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Result<VulkanTexture, VulkanError> {
        type CacheMap = HashMap<ContextId<VulkanTexture>, Arc<ImageInner>>;
        let cache = surface.map(|surface_data| {
            surface_data
                .data_map
                .get_or_insert_threadsafe(|| Arc::new(Mutex::new(CacheMap::new())))
                .clone()
        });

        with_buffer_contents(buffer, |ptr, len, data| {
            let fourcc = shm_format_to_fourcc(data.format).ok_or(VulkanError::UnsupportedWlPixelFormat(data.format))?;
            if !self.mem_formats.contains(&fourcc) {
                return Err(VulkanError::UnsupportedWlPixelFormat(data.format));
            }
            let (_, _, bpp) = format_info(fourcc)?;
            let size = Size::<i32, BufferCoord>::from((data.width, data.height));
            let expected = (data.offset + (data.height - 1) * data.stride + data.width * bpp as i32) as usize;
            if len < expected {
                return Err(VulkanError::IncompleteBuffer { expected, actual: len });
            }

            let id = self.context_id();
            let cached = cache.as_ref().and_then(|cache| {
                cache
                    .lock()
                    .unwrap()
                    .get(&id)
                    .filter(|image| image.size == size && image.fourcc == fourcc)
                    .cloned()
            });
            let (image, full) = match cached {
                Some(image) => (image, false),
                None => {
                    let image = self.create_image(fourcc, size, vk::ImageUsageFlags::TRANSFER_SRC)?;
                    if let Some(cache) = cache.as_ref() {
                        cache.lock().unwrap().insert(id, image.clone());
                    }
                    (image, true)
                }
            };

            let base = unsafe { ptr.add(data.offset as usize) };
            let row_length = (data.stride / bpp as i32) as u32;
            if full || damage.is_empty() {
                self.upload(&image, base, row_length, Rectangle::from_size(size))?;
            } else {
                for rect in damage {
                    if let Some(rect) = rect.intersection(Rectangle::from_size(size)) {
                        self.upload(&image, base, row_length, rect)?;
                    }
                }
            }
            Ok(VulkanTexture::new(image))
        })?
    }
}

#[cfg(feature = "wayland_frontend")]
impl VulkanRenderer {
    /// Gives a texture imported for a surface the surface's colour description.
    fn tag_surface_color(&self, texture: &VulkanTexture, surface: Option<&SurfaceData>) {
        let description = surface
            .and_then(crate::wayland::color_management::surface_color)
            .unwrap_or(ColorDescription::SRGB);
        self.set_texture_color(texture, self.color_id(&description));
    }
}

#[cfg(feature = "wayland_frontend")]
impl ImportMemWl for VulkanRenderer {
    fn import_shm_buffer(
        &mut self,
        buffer: &wl_buffer::WlBuffer,
        surface: Option<&SurfaceData>,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Result<VulkanTexture, VulkanError> {
        let texture = self.import_shm_untagged(buffer, surface, damage)?;
        self.tag_surface_color(&texture, surface);
        Ok(texture)
    }

    fn shm_formats(&self) -> Box<dyn Iterator<Item = wl_shm::Format>> {
        Box::new(
            self.mem_formats
                .clone()
                .into_iter()
                .filter_map(crate::wayland::shm::fourcc_to_shm_format),
        )
    }
}

impl ImportDma for VulkanRenderer {
    fn import_dmabuf(
        &mut self,
        dmabuf: &Dmabuf,
        _damage: Option<&[Rectangle<i32, BufferCoord>]>,
    ) -> Result<VulkanTexture, VulkanError> {
        let weak = dmabuf.weak();
        if let Some(image) = self.dmabuf_textures.get(&weak) {
            return Ok(VulkanTexture::new(image.clone()));
        }
        let image = self.import_dmabuf_image(dmabuf, false)?;
        self.dmabuf_textures.insert(weak, image.clone());
        Ok(VulkanTexture::new(image))
    }

    fn dmabuf_formats(&self) -> FormatSet {
        self.dmabuf_formats.texture.clone()
    }

    fn has_dmabuf_format(&self, format: DrmFormat) -> bool {
        self.dmabuf_formats.texture.contains(&format)
    }
}

#[cfg(feature = "wayland_frontend")]
impl ImportDmaWl for VulkanRenderer {
    fn import_dma_buffer(
        &mut self,
        buffer: &wl_buffer::WlBuffer,
        surface: Option<&SurfaceData>,
        damage: &[Rectangle<i32, BufferCoord>],
    ) -> Result<VulkanTexture, VulkanError> {
        let dmabuf = crate::wayland::dmabuf::get_dmabuf(buffer).expect("import_dma_buffer without checking buffer type?");
        let texture = self.import_dmabuf(dmabuf, Some(damage))?;
        self.tag_surface_color(&texture, surface);
        Ok(texture)
    }
}

#[cfg(all(feature = "wayland_frontend", feature = "backend_egl", feature = "use_system_lib"))]
impl crate::backend::renderer::ImportEgl for VulkanRenderer {
    fn bind_wl_display(&mut self, _display: &wayland_server::DisplayHandle) -> Result<(), crate::backend::egl::Error> {
        Err(crate::backend::egl::Error::NoEGLDisplayBound)
    }

    fn unbind_wl_display(&mut self) {}

    fn egl_reader(&self) -> Option<&crate::backend::egl::display::EGLBufferReader> {
        None
    }

    fn import_egl_buffer(
        &mut self,
        _buffer: &wl_buffer::WlBuffer,
        _surface: Option<&SurfaceData>,
        _damage: &[Rectangle<i32, BufferCoord>],
    ) -> Result<VulkanTexture, VulkanError> {
        Err(VulkanError::NotUpdatable)
    }
}

impl ExportMem for VulkanRenderer {
    type TextureMapping = VulkanMapping;

    fn copy_framebuffer(
        &mut self,
        target: &VulkanTarget<'_>,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<VulkanMapping, VulkanError> {
        let image = target.image.clone();
        self.read_image(&image, region, format)
    }

    fn copy_texture(
        &mut self,
        texture: &VulkanTexture,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<VulkanMapping, VulkanError> {
        let image = texture.0.clone();
        self.read_image(&image, region, format)
    }

    fn can_read_texture(&mut self, _texture: &VulkanTexture) -> Result<bool, VulkanError> {
        Ok(true)
    }

    fn map_texture<'a>(&mut self, texture_mapping: &'a VulkanMapping) -> Result<&'a [u8], VulkanError> {
        texture_mapping.bytes()
    }
}

impl Bind<Dmabuf> for VulkanRenderer {
    fn bind<'a>(&mut self, target: &'a mut Dmabuf) -> Result<VulkanTarget<'a>, VulkanError> {
        let weak = target.weak();
        let image = match self.dmabuf_targets.get(&weak) {
            Some(image) => image.clone(),
            None => {
                let image = self.import_dmabuf_image(target, true)?;
                self.dmabuf_targets.insert(weak, image.clone());
                image
            }
        };
        Ok(VulkanTarget {
            image,
            dmabuf: Some(target),
        })
    }

    fn supported_formats(&self) -> Option<FormatSet> {
        Some(self.dmabuf_formats.render.clone())
    }
}

impl Bind<VulkanTexture> for VulkanRenderer {
    fn bind<'a>(&mut self, target: &'a mut VulkanTexture) -> Result<VulkanTarget<'a>, VulkanError> {
        if target.0.attach_view.is_none() {
            return Err(VulkanError::NotRenderable);
        }
        Ok(VulkanTarget {
            image: target.0.clone(),
            dmabuf: None,
        })
    }

    fn supported_formats(&self) -> Option<FormatSet> {
        Some(
            self.mem_formats
                .iter()
                .map(|code| DrmFormat {
                    code: *code,
                    modifier: Modifier::Invalid,
                })
                .collect(),
        )
    }
}

impl Offscreen<VulkanTexture> for VulkanRenderer {
    fn create_buffer(&mut self, format: Fourcc, size: Size<i32, BufferCoord>) -> Result<VulkanTexture, VulkanError> {
        Ok(VulkanTexture::new(self.create_image(
            format,
            size,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        )?))
    }
}

#[repr(C)]
#[allow(non_camel_case_types)]
struct dma_buf_import_sync_file {
    flags: u32,
    fd: i32,
}

const DMA_BUF_SYNC_WRITE: u32 = 2;
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: rustix::ioctl::Opcode =
    rustix::ioctl::opcode::write::<dma_buf_import_sync_file>(b'b', 3);

/// Attaches `fence` as the write fence of `dmabuf`, for consumers relying on implicit sync.
fn attach_write_fence(dmabuf: &Dmabuf, fence: &VulkanFence) {
    let Some(fd) = fence.fd.as_ref() else {
        return;
    };
    for plane in dmabuf.handles() {
        let result = unsafe {
            rustix::ioctl::ioctl(
                plane,
                Setter::<DMA_BUF_IOCTL_IMPORT_SYNC_FILE, _>::new(dma_buf_import_sync_file {
                    flags: DMA_BUF_SYNC_WRITE,
                    fd: fd.as_fd().as_raw_fd(),
                }),
            )
        };
        if let Err(err) = result {
            warn!("Attaching the render fence to a dmabuf failed: {}", err);
        }
    }
}

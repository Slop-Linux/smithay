use std::ffi::CStr;

use ash::vk;

use crate::backend::allocator::Fourcc;
#[cfg(feature = "wayland_frontend")]
use wayland_server::protocol::wl_shm;

/// Errors of the [`VulkanRenderer`](super::VulkanRenderer).
#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    /// A Vulkan call failed.
    #[error("Vulkan call failed: {0}")]
    Vk(#[from] vk::Result),
    /// The physical device lacks a device extension the renderer is built on.
    #[error("Missing device extension {0:?}")]
    MissingExtension(&'static CStr),
    /// The physical device lacks a feature the renderer is built on.
    #[error("Missing device feature {0}")]
    MissingFeature(&'static str),
    /// The physical device reports an API version below 1.4.
    #[error("Vulkan 1.4 is required, device reports {0}")]
    ApiVersion(crate::backend::vulkan::version::Version),
    /// No queue family supports graphics.
    #[error("No graphics queue family")]
    NoGraphicsQueue,
    /// The format has no Vulkan equivalent known to the renderer.
    #[error("Unsupported pixel format {0:?}")]
    UnsupportedPixelFormat(Fourcc),
    /// The wl_shm format has no Vulkan equivalent known to the renderer.
    #[cfg(feature = "wayland_frontend")]
    #[error("Unsupported wl_shm format {0:?}")]
    UnsupportedWlPixelFormat(wl_shm::Format),
    /// The format and modifier combination is not supported for the requested usage.
    #[error("Unsupported dmabuf format {0:?}")]
    UnsupportedDmabufFormat(crate::backend::allocator::Format),
    /// The dmabuf's planes do not match the modifier's memory plane count.
    #[error("Dmabuf has {planes} planes, modifier needs {expected}")]
    PlaneCount {
        /// Planes of the dmabuf
        planes: usize,
        /// Memory planes of the modifier
        expected: u32,
    },
    /// No memory type satisfies the requirements.
    #[error("No suitable memory type")]
    NoMemoryType,
    /// The buffer is smaller than the image it describes.
    #[error("Buffer too small: expected {expected} bytes, got {actual}")]
    IncompleteBuffer {
        /// Expected size
        expected: usize,
        /// Actual size
        actual: usize,
    },
    /// A shader failed to compile.
    #[error("Shader compilation failed: {0}")]
    Shader(String),
    /// The texture cannot be used as a render target.
    #[error("Texture is not renderable")]
    NotRenderable,
    /// The texture was not created from memory and cannot be updated.
    #[error("Texture cannot be updated from memory")]
    NotUpdatable,
    /// Waiting on a sync point was interrupted.
    #[error("Waiting for a sync point was interrupted")]
    SyncInterrupted,
    /// Accessing the dmabuf failed.
    #[error("Dmabuf ioctl failed: {0}")]
    Dmabuf(#[from] std::io::Error),
    /// Accessing a wl_buffer failed.
    #[cfg(feature = "wayland_frontend")]
    #[error("Error accessing the buffer ({0:?})")]
    BufferAccess(#[from] crate::wayland::shm::BufferAccessError),
}
